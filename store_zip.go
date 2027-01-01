package zarr

import (
	"archive/zip"
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
)

// ---------------------------------------------------------------------------
// ZipStore

// ZipStore reads a Zarr hierarchy from a zip archive, as zarr-python's
// ZipStore writes it, or builds one (CreateZipStore). After Close, every
// method fails with an error wrapping fs.ErrClosed.
type ZipStore struct {
	// mu is held to read the fields below, and to use them for reading
	// or writing; Close holds it exclusively, so it waits for calls in
	// progress and later calls see closed.
	mu       sync.RWMutex
	closed   bool
	closeErr error // what Close returned

	ra     io.ReaderAt
	size   int64 // of the archive
	closer io.Closer
	files  map[string]*zip.File

	// Writing: values are kept in memory and the archive is written on
	// Close, to the temporary file tmp, which then replaces path.
	mem       *MemoryStore
	out       io.WriteCloser
	tmp, path string
}

// errZipClosed is returned by every method of a closed ZipStore.
var errZipClosed = fmt.Errorf("zarr: ZipStore: %w", fs.ErrClosed)

// OpenZipStore opens a zip archive for reading.
func OpenZipStore(path string) (*ZipStore, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	s, err := NewZipStoreReader(f, fi.Size())
	if err != nil {
		f.Close()
		return nil, err
	}
	s.closer = f
	return s, nil
}

// NewZipStoreReader reads a zip archive from r.
func NewZipStoreReader(r io.ReaderAt, size int64) (*ZipStore, error) {
	zr, err := zip.NewReader(r, size)
	if err != nil {
		return nil, err
	}
	s := &ZipStore{ra: r, size: size, files: map[string]*zip.File{}}
	for _, f := range zr.File {
		if !strings.HasSuffix(f.Name, "/") {
			s.files[strings.TrimPrefix(f.Name, "/")] = f // later duplicates win
		}
	}
	return s, nil
}

// CreateZipStore returns a writable store that writes a zip archive
// (entries stored uncompressed, like zarr-python's default) to path when
// closed. The archive is written to a temporary file beside path (named
// like LocalStore's, ".zarr-go-tmp-" and a random suffix), which replaces
// path only once it is complete: until then a file at path is unchanged.
// A store never closed leaves the temporary file behind. The umask decides
// who can read and write a new archive. One that replaces a file has the
// mode of that file, as in zarr-python, which writes into it.
func CreateZipStore(path string) (*ZipStore, error) {
	old, _ := os.Stat(path)
	if old != nil && old.IsDir() {
		return nil, &fs.PathError{Op: "create", Path: path, Err: syscall.EISDIR}
	}
	f, err := createTemp(filepath.Dir(path))
	if err != nil {
		return nil, err
	}
	if old != nil {
		if err := f.Chmod(old.Mode().Perm()); err != nil {
			f.Close()
			os.Remove(f.Name())
			return nil, err
		}
	}
	return &ZipStore{mem: NewMemoryStore(), out: f, tmp: f.Name(), path: path}, nil
}

func (s *ZipStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.closed {
		return nil, false, errZipClosed
	}
	if s.mem != nil {
		return s.mem.Get(ctx, key, r)
	}
	f, ok := s.files[key]
	if !ok {
		return nil, false, nil
	}
	if f.Method == zip.Store && !r.IsFull() {
		off, err := f.DataOffset()
		if err != nil {
			return nil, true, err
		}
		// What reading the whole entry checks, but its checksum: the
		// entry lies in the archive, and its sizes agree. Because of the
		// checksum the size is not reported (see ReportValue): chunks that
		// are not in shards are then read whole.
		size := f.UncompressedSize64
		if f.CompressedSize64 != size || size > uint64(s.size) || off > s.size-int64(size) {
			return nil, true, fmt.Errorf("zarr: zip entry %q: %w", key, zip.ErrFormat)
		}
		b, err := readRange(s.ra, off, int64(size), r)
		return b, true, err
	}
	rc, err := f.Open()
	if err != nil {
		return nil, true, err
	}
	defer rc.Close()
	data, err := io.ReadAll(rc)
	if err != nil {
		return nil, true, err
	}
	b, err := r.Slice(data)
	return b, true, err
}

func (s *ZipStore) Set(ctx context.Context, key string, value []byte) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	switch {
	case s.closed:
		return errZipClosed
	case s.mem == nil:
		return ErrReadOnly
	}
	return s.mem.Set(ctx, key, value)
}

// SetIfNotExists stores value under key unless the key has a value, which
// it keeps.
func (s *ZipStore) SetIfNotExists(ctx context.Context, key string, value []byte) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	switch {
	case s.closed:
		return errZipClosed
	case s.mem == nil:
		return ErrReadOnly
	}
	return s.mem.SetIfNotExists(ctx, key, value)
}

func (s *ZipStore) Delete(ctx context.Context, key string) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	switch {
	case s.closed:
		return errZipClosed
	case s.mem == nil:
		return ErrReadOnly
	}
	return s.mem.Delete(ctx, key)
}

func (s *ZipStore) List(ctx context.Context, prefix string) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.list(ctx, prefix)
}

// list is List, for callers holding mu.
func (s *ZipStore) list(ctx context.Context, prefix string) ([]string, error) {
	if s.closed {
		return nil, errZipClosed
	}
	if s.mem != nil {
		return s.mem.List(ctx, prefix)
	}
	var out []string
	for k := range s.files {
		if strings.HasPrefix(k, prefix) {
			out = append(out, k)
		}
	}
	slices.Sort(out)
	return out, nil
}

func (s *ZipStore) ListDir(ctx context.Context, prefix string) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	keys, err := s.list(ctx, prefix)
	if err != nil {
		return nil, err
	}
	return listDirFromList(keys, prefix), nil
}

// Close writes the archive (for stores from CreateZipStore) and releases
// the file and the values written. It waits for calls in progress; every
// call after it fails with an error wrapping fs.ErrClosed. Calling Close
// again returns what the first call returned.
func (s *ZipStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return s.closeErr
	}
	s.closed = true
	s.closeErr = s.release()
	s.ra, s.closer, s.files, s.mem, s.out = nil, nil, nil, nil, nil
	return s.closeErr
}

// release writes the archive, if the store was created to write one, and
// closes the file.
func (s *ZipStore) release() error {
	if s.out == nil {
		if s.closer != nil {
			return s.closer.Close()
		}
		return nil
	}
	err := s.writeArchive(s.out)
	if cerr := s.out.Close(); err == nil { // closed even if writing failed
		err = cerr
	}
	if s.tmp == "" {
		return err
	}
	if err == nil {
		err = os.Rename(s.tmp, s.path)
	}
	if err != nil {
		os.Remove(s.tmp)
	}
	return err
}

func (s *ZipStore) writeArchive(out io.Writer) error {
	zw := zip.NewWriter(out)
	keys, _ := s.mem.List(context.Background(), "")
	for _, k := range keys {
		v, _, _ := s.mem.Get(context.Background(), k, ByteRange{})
		w, err := zw.CreateHeader(&zip.FileHeader{Name: k, Method: zip.Store})
		if err != nil {
			return err
		}
		if _, err := w.Write(v); err != nil {
			return err
		}
	}
	return zw.Close()
}

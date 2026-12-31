package zarr

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"
)

// Errors from the file system reach the caller: a chunk that cannot be
// read is an error, not a missing chunk (read as the fill value).
func TestLocalStoreErrors(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("needs file permissions that apply")
	}
	ctx := context.Background()
	dir := t.TempDir()
	s := NewLocalStore(dir)
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "int32"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Set(ctx, seqInt32(4)); err != nil {
		t.Fatal(err)
	}
	chunks := filepath.Join(dir, "a", "c")
	chmod := func(name string, mode os.FileMode) {
		t.Helper()
		if err := os.Chmod(name, mode); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() { os.Chmod(chunks, 0o755) })

	chmod(filepath.Join(chunks, "0"), 0)
	if _, err := a.ReadAll(ctx); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("reading an unreadable chunk: %v", err)
	}
	chmod(filepath.Join(chunks, "0"), 0o644)

	chmod(chunks, 0o555)
	if err := a.Set(ctx, seqInt32(4)); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("writing to a read-only directory: %v", err)
	}
	if err := a.Resize(ctx, []uint64{2}); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("resizing in a read-only directory: %v", err)
	}
	if err := s.Set(ctx, "a/c/x/y", nil); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("creating a directory in a read-only one: %v", err)
	}
	chmod(chunks, 0)
	if _, err := s.List(ctx, ""); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("List of an unreadable directory: %v", err)
	}
	// Only directories that can hold a key with the prefix are read.
	if keys, err := s.List(ctx, "a/zarr"); err != nil || len(keys) != 1 {
		t.Errorf("List beside an unreadable directory: %q, %v", keys, err)
	}
	if _, err := s.ListDir(ctx, "a/c/"); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("ListDir of an unreadable directory: %v", err)
	}
	if _, _, err := s.Get(ctx, "a/c/0", ByteRange{}); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("Get below an unreadable directory: %v", err)
	}
	fsys := NewFSStore(os.DirFS(dir))
	if _, err := fsys.ListDir(ctx, "a/c/"); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("FSStore ListDir of an unreadable directory: %v", err)
	}
	if _, _, err := fsys.Get(ctx, "a/c/0", ByteRange{}); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("FSStore Get below an unreadable directory: %v", err)
	}
	if err := s.Delete(ctx, "a/c/0"); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("Delete below an unreadable directory: %v", err)
	}
	chmod(chunks, 0o755)

	// A file cannot replace a directory, nor a directory a file; the
	// temporary file is removed.
	if err := s.Set(ctx, "a/c", []byte("x")); err == nil {
		t.Error("Set over a directory accepted")
	}
	if err := s.Set(ctx, "a/zarr.json/x", []byte("x")); err == nil {
		t.Error("Set below a file accepted")
	}
	if names, _ := os.ReadDir(filepath.Join(dir, "a")); len(names) != 2 {
		t.Errorf("left in a/: %v", names)
	}
	if got, err := a.ReadAll(ctx); err != nil || !bytes.Equal(got.Data, seqInt32(4).Data) {
		t.Errorf("after the failures: %v, %v", got, err)
	}
}

// brokenFS fails on the file or directory named fail: "open" fails to
// open it, "stat" to stat it, "read" to read it, "readdir" to list it, and
// "grown" reports a file 4 bytes longer than it is (truncated after
// being statted).
type brokenFS struct {
	fstest.MapFS
	fail, how string
}

func (f brokenFS) Open(name string) (fs.File, error) {
	if name == f.fail && f.how == "open" {
		return nil, &fs.PathError{Op: "open", Path: name, Err: errInjected}
	}
	file, err := f.MapFS.Open(name)
	if err != nil || name != f.fail {
		return file, err
	}
	return brokenFile{file.(readerAtFile), f.how}, nil
}

func (f brokenFS) ReadDir(name string) ([]fs.DirEntry, error) {
	if name == f.fail && f.how == "readdir" {
		return nil, &fs.PathError{Op: "readdir", Path: name, Err: errInjected}
	}
	return f.MapFS.ReadDir(name)
}

type readerAtFile interface {
	fs.File
	io.ReaderAt
}

type brokenFile struct {
	readerAtFile
	how string
}

func (f brokenFile) Stat() (fs.FileInfo, error) {
	fi, err := f.readerAtFile.Stat()
	switch f.how {
	case "stat":
		return nil, errInjected
	case "grown":
		return grownInfo{fi}, err
	}
	return fi, err
}

func (f brokenFile) Read(p []byte) (int, error) {
	if f.how == "read" {
		return 0, errInjected
	}
	return f.readerAtFile.Read(p)
}

func (f brokenFile) ReadAt(p []byte, off int64) (int, error) {
	if f.how == "read" {
		return 0, errInjected
	}
	return f.readerAtFile.ReadAt(p, off)
}

type grownInfo struct{ fs.FileInfo }

func (i grownInfo) Size() int64 { return i.FileInfo.Size() + 4 }

func TestFSStoreErrors(t *testing.T) {
	ctx := context.Background()
	files := fstest.MapFS{"a/zarr.json": {Data: []byte("{}")}, "a/c/0": {Data: []byte("0123456789")}}
	for _, tc := range []struct {
		fail, how string
		r         ByteRange
	}{
		{"a/c/0", "open", ByteRange{}},
		{"a/c/0", "stat", ByteRange{}},
		{"a/c/0", "read", ByteRange{}},
		{"a/c/0", "read", ByteRange{Offset: 2}},
		{"a/c/0", "grown", ByteRange{Offset: 8}},
		{"a/c/0", "grown", ByteRange{Offset: -3}},
	} {
		s := NewFSStore(brokenFS{files, tc.fail, tc.how})
		// A failed read is no range outside the value, even one that
		// found fewer bytes than the size said.
		if got, _, err := s.Get(ctx, "a/c/0", tc.r); err == nil || errors.Is(err, ErrOutOfRange) {
			t.Errorf("%s %s, Get(%v) = %q, %v", tc.how, tc.fail, tc.r, got, err)
		}
	}
	s := NewFSStore(brokenFS{files, "a/c", "readdir"})
	if _, err := s.List(ctx, ""); !errors.Is(err, errInjected) {
		t.Errorf("List: %v", err)
	}
	if keys, err := s.List(ctx, "a/zarr"); err != nil || len(keys) != 1 {
		t.Errorf("List beside a directory that cannot be read: %q, %v", keys, err)
	}
	if _, err := s.ListDir(ctx, "a/c/"); !errors.Is(err, errInjected) {
		t.Errorf("ListDir: %v", err)
	}
}

// failingReaderAt fails reads at or past from.
type failingReaderAt struct {
	io.ReaderAt
	from int64
}

func (r *failingReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if off+int64(len(p)) > r.from {
		return 0, errInjected
	}
	return r.ReaderAt.ReadAt(p, off)
}

// failingWriter fails every write, and records being closed.
type failingWriter struct{ closed bool }

func (w *failingWriter) Write([]byte) (int, error) { return 0, errInjected }
func (w *failingWriter) Close() error              { w.closed = true; return nil }

func TestZipStoreErrors(t *testing.T) {
	ctx := context.Background()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, e := range []struct {
		name   string
		method uint16
	}{{"stored", zip.Store}, {"deflated", zip.Deflate}} {
		w, _ := zw.CreateHeader(&zip.FileHeader{Name: e.name, Method: e.method})
		w.Write([]byte(strings.Repeat(e.name, 10)))
	}
	zw.Close()
	archive := bytes.NewReader(buf.Bytes())

	if _, err := NewZipStoreReader(&failingReaderAt{archive, 0}, archive.Size()); !errors.Is(err, errInjected) {
		t.Errorf("unreadable directory: %v", err)
	}
	for _, key := range []string{"stored", "deflated"} {
		fr := &failingReaderAt{archive, math.MaxInt64}
		zs, err := NewZipStoreReader(fr, archive.Size())
		if err != nil {
			t.Fatal(err)
		}
		dataOff, err := zs.files[key].DataOffset()
		if err != nil {
			t.Fatal(err)
		}
		// The entry's local header: 30 bytes and its name.
		headerOff := dataOff - 30 - int64(len(key))
		if !bytes.HasPrefix(buf.Bytes()[headerOff:], []byte("PK\x03\x04")) {
			t.Fatalf("%s: no local header at %d", key, headerOff)
		}
		for name, from := range map[string]int64{"header": headerOff, "data": dataOff} {
			fr.from = from
			for _, r := range []ByteRange{{}, {Offset: 2, Length: 3}} {
				if got, _, err := zs.Get(ctx, key, r); !errors.Is(err, errInjected) {
					t.Errorf("%s, unreadable %s, Get(%v) = %q, %v", key, name, r, got, err)
				}
			}
		}
	}

	dir := t.TempDir()
	notZip := filepath.Join(dir, "not.zip")
	os.WriteFile(notZip, []byte("not a zip archive"), 0o644)
	for _, path := range []string{notZip, filepath.Join(dir, "missing.zip")} {
		if _, err := OpenZipStore(path); err == nil {
			t.Errorf("OpenZipStore(%s) accepted", filepath.Base(path))
		}
	}
	if _, err := CreateZipStore(filepath.Join(dir, "missing", "new.zip")); err == nil {
		t.Error("CreateZipStore in a missing directory accepted")
	}
	// Writing the archive fails: the file is closed anyway.
	w := &failingWriter{}
	zs := &ZipStore{mem: NewMemoryStore(), out: w}
	zs.Set(ctx, "zarr.json", []byte("{}"))
	if err := zs.Close(); !errors.Is(err, errInjected) || !w.closed {
		t.Errorf("Close = %v, closed %v", err, w.closed)
	}
	if err := zs.Close(); !errors.Is(err, errInjected) {
		t.Errorf("second Close = %v, want the first one's error", err)
	}
}

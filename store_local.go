package zarr

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
)

// LocalStore stores keys as files below a directory, the layout
// zarr-python's LocalStore uses. Writes go to a temporary file that is
// then renamed, so readers never see partial values. Temporary files are
// named ".zarr-go-tmp-" and a random suffix, so no part of a key may start
// with ".zarr-go-tmp-"; List and ListDir leave out the files an
// interrupted write leaves behind, and nothing else. A key below a file
// (such as "README.txt/zarr.json") is missing, as in zarr-python. The umask
// decides who can read and write new files and directories, as for those
// zarr-python creates.
type LocalStore struct {
	root     string
	readOnly bool
}

// NewLocalStore returns a store rooted at dir (created on first write; ""
// is the current directory).
func NewLocalStore(dir string) *LocalStore { return &LocalStore{root: dir} }

// NewLocalStoreReadOnly returns a store rooted at dir that refuses writes.
func NewLocalStoreReadOnly(dir string) *LocalStore { return &LocalStore{root: dir, readOnly: true} }

// Root returns the store's directory.
func (s *LocalStore) Root() string { return s.root }

func (s *LocalStore) file(key string) (string, error) {
	if key == "" {
		return filepath.Clean(s.root), nil
	}
	if strings.HasPrefix(key, "/") || strings.Contains(key, "\\") {
		return "", fmt.Errorf("zarr: invalid key %q", key)
	}
	for _, part := range strings.Split(key, "/") {
		if part == "" || part == "." || part == ".." {
			return "", fmt.Errorf("zarr: invalid key %q", key)
		}
		if isTempName(part) {
			return "", fmt.Errorf("zarr: invalid key %q: names starting with %q are LocalStore's temporary files", key, tempPrefix)
		}
	}
	return filepath.Join(s.root, filepath.FromSlash(key)), nil
}

func (s *LocalStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	name, err := s.file(key)
	if err != nil {
		return nil, false, err
	}
	f, err := os.Open(name)
	if err != nil {
		if missingPath(err) || errors.Is(err, fs.ErrInvalid) {
			return nil, false, nil
		}
		return nil, false, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, false, err
	}
	if fi.IsDir() {
		return nil, false, nil
	}
	ReportValue(ctx, ValueInfo{Size: fi.Size()})
	b, err := readRange(f, 0, fi.Size(), r)
	return b, true, err
}

func (s *LocalStore) Set(_ context.Context, key string, value []byte) error {
	if s.readOnly {
		return ErrReadOnly
	}
	name, err := s.file(key)
	if err != nil {
		return err
	}
	tmp, err := writeTemp(name, value)
	if err != nil {
		return err
	}
	if err := os.Rename(tmp, name); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

// SetIfNotExists stores value under key unless the key has a value, which
// it keeps, as zarr-python's LocalStore does with an exclusive create. The
// value is written to a temporary file and then hard-linked into place,
// which fails if a file is there, so readers never see part of it. Where
// the file system has no hard links, the file is created exclusively and
// written in place.
func (s *LocalStore) SetIfNotExists(_ context.Context, key string, value []byte) error {
	if s.readOnly {
		return ErrReadOnly
	}
	name, err := s.file(key)
	if err != nil {
		return err
	}
	tmp, err := writeTemp(name, value)
	if err != nil {
		return err
	}
	defer os.Remove(tmp)
	err = linkFile(tmp, name)
	if err == nil || errors.Is(err, fs.ErrExist) {
		return nil
	}
	f, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
	if errors.Is(err, fs.ErrExist) {
		return nil
	}
	if err != nil {
		return err
	}
	_, err = f.Write(value)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(name)
	}
	return err
}

// linkFile is os.Link, which tests replace.
var linkFile = os.Link

// createTemp creates a temporary file in dir with the mode that the umask
// leaves of 0666. os.CreateTemp creates files that only their owner can
// read, whatever the umask is.
func createTemp(dir string) (*os.File, error) {
	// With 130 random bits the name is a new one.
	return os.OpenFile(filepath.Join(dir, tempPrefix+rand.Text()), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
}

// writeTemp writes value to a new temporary file beside name (creating
// its directory) and returns the file's name.
func writeTemp(name string, value []byte) (string, error) {
	if err := os.MkdirAll(filepath.Dir(name), 0o777); err != nil {
		return "", err
	}
	tmp, err := createTemp(filepath.Dir(name))
	if err != nil {
		return "", err
	}
	if _, err := tmp.Write(value); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return "", err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return "", err
	}
	return tmp.Name(), nil
}

// Delete removes a key; deleting a directory removes everything below it,
// as zarr-python's LocalStore does. Of a symbolic link it removes the link
// and keeps what it points to (zarr-python 3.4.1 raises OSError for a link
// to a directory). A key below a file is missing, as Get reads it, so
// deleting it is not an error (zarr-python raises NotADirectoryError there).
func (s *LocalStore) Delete(_ context.Context, key string) error {
	if s.readOnly {
		return ErrReadOnly
	}
	name, err := s.file(key)
	if err != nil {
		return err
	}
	fi, err := os.Lstat(name)
	if missingPath(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if fi.IsDir() {
		return os.RemoveAll(name)
	}
	if err := os.Remove(name); err != nil && !missingPath(err) {
		return err
	}
	return nil
}

// checkOverwrite refuses to overwrite the node at key if a symbolic link or
// a file is there instead of a directory, as zarr-python does. Behind a link
// are files outside the store, or those of another node. The store's own
// directory may be a link, because what it points to is the store.
func (s *LocalStore) checkOverwrite(key string) error {
	name, err := s.file(key)
	if err != nil || key == "" {
		return err
	}
	if fi, err := os.Lstat(name); err == nil && !fi.IsDir() {
		return fmt.Errorf("zarr: cannot overwrite %q: %s is a symbolic link or a file, not a directory", key, name)
	}
	return nil
}

// List returns the keys that start with prefix. It reads the directory that
// prefix names and those below it, and no others. That directory may be a
// symbolic link or be reached through one, as with Get. Links below it are
// not followed, as in zarr-python, but listed like files, even those to a
// directory: Overwrite then removes the link and keeps what it points to.
func (s *LocalStore) List(_ context.Context, prefix string) ([]string, error) {
	parent := path.Dir(prefix)
	if parent == "." {
		parent = ""
	}
	dir, err := s.file(parent)
	if err != nil {
		return nil, nil // no key starts with prefix
	}
	dir += string(filepath.Separator) // WalkDir then follows a link
	var out []string
	err = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if missingPath(err) {
			return nil
		}
		if err != nil || p == dir {
			return err
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		key := path.Join(parent, filepath.ToSlash(rel))
		if d.IsDir() {
			if !strings.HasPrefix(key, prefix) {
				return fs.SkipDir
			}
			return nil
		}
		if strings.HasPrefix(key, prefix) && !isTempName(d.Name()) {
			out = append(out, key)
		}
		return nil
	})
	slices.Sort(out)
	return out, err
}

// tempPrefix starts the names of the files Set writes before renaming
// them into place. No key may use it, so leaving these names out of
// listings never hides a key.
const tempPrefix = ".zarr-go-tmp-"

func isTempName(name string) bool { return strings.HasPrefix(name, tempPrefix) }

// missingPath reports whether err says nothing is at a path: it does not
// exist, or it runs through a file (ENOTDIR), which has nothing below it.
// zarr-python's LocalStore reads both as missing. Other errors, such as a
// permission denied, are not.
func missingPath(err error) bool {
	return errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ENOTDIR)
}

func (s *LocalStore) ListDir(_ context.Context, prefix string) ([]string, error) {
	dir, err := s.file(strings.TrimSuffix(prefix, "/"))
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if missingPath(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if !isTempName(e.Name()) {
			out = append(out, e.Name())
		}
	}
	slices.Sort(out)
	return out, nil
}

// ---------------------------------------------------------------------------
// FSStore

// FSStore is a read-only store over an io/fs.FS, such as os.DirFS or an
// embed.FS holding a Zarr hierarchy. As in LocalStore, a key below a file
// is missing.
type FSStore struct{ fsys fs.FS }

// NewFSStore returns a store reading from fsys.
func NewFSStore(fsys fs.FS) *FSStore { return &FSStore{fsys: fsys} }

func (s *FSStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	if !fs.ValidPath(key) {
		return nil, false, nil
	}
	f, err := s.fsys.Open(key)
	if err != nil {
		if missingPath(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, false, err
	}
	if fi.IsDir() {
		return nil, false, nil
	}
	ReportValue(ctx, ValueInfo{Size: fi.Size()})
	if ra, ok := f.(io.ReaderAt); ok && !r.IsFull() {
		b, err := readRange(ra, 0, fi.Size(), r)
		return b, true, err
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, true, err
	}
	b, err := r.Slice(data)
	return b, true, err
}

// List returns the keys that start with prefix. As LocalStore's List, it
// reads only the directory that prefix names and those below it, and
// follows that directory if it is a symbolic link, but none below it.
func (s *FSStore) List(_ context.Context, prefix string) ([]string, error) {
	dir := path.Dir(prefix)
	if !fs.ValidPath(dir) {
		return nil, nil // no key starts with prefix
	}
	var out []string
	err := fs.WalkDir(s.fsys, dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			if p != "." && missingPath(err) {
				return nil
			}
			return err
		}
		switch {
		case p == dir:
		case !strings.HasPrefix(p, prefix):
			if d.IsDir() {
				return fs.SkipDir
			}
		case !d.IsDir():
			out = append(out, p)
		}
		return nil
	})
	slices.Sort(out)
	return out, err
}

func (s *FSStore) ListDir(_ context.Context, prefix string) ([]string, error) {
	dir := strings.TrimSuffix(prefix, "/")
	if dir == "" {
		dir = "."
	}
	entries, err := fs.ReadDir(s.fsys, dir)
	if missingPath(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	out := make([]string, len(entries))
	for i, e := range entries {
		out[i] = e.Name()
	}
	slices.Sort(out)
	return out, nil
}

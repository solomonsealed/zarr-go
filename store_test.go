package zarr

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/fstest"
)

// storeContract exercises the Store interfaces.
func storeContract(t *testing.T, s Store) {
	t.Helper()
	ctx := context.Background()
	ws, writable := s.(WritableStore)
	if !writable {
		t.Fatal("store is not writable")
	}
	if _, ok, err := s.Get(ctx, "missing", ByteRange{}); ok || err != nil {
		t.Fatalf("missing key: ok=%v err=%v", ok, err)
	}
	for k, v := range map[string]string{"zarr.json": "{}", "a/zarr.json": "{}", "a/c/0/1": "0123456789", "b/x": ""} {
		if err := ws.Set(ctx, k, []byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		r    ByteRange
		want string
	}{{ByteRange{}, "0123456789"}, {ByteRange{Offset: 3, Length: 4}, "3456"}, {ByteRange{Offset: 7}, "789"}, {ByteRange{Offset: -2}, "89"}} {
		got, ok, err := s.Get(ctx, "a/c/0/1", tc.r)
		if err != nil || !ok || string(got) != tc.want {
			t.Errorf("Get(%v) = %q, %v, %v", tc.r, got, ok, err)
		}
	}
	if got, ok, err := s.Get(ctx, "b/x", ByteRange{}); !ok || err != nil || len(got) != 0 {
		t.Errorf("empty value: %q %v %v", got, ok, err)
	}
	checkOutside(t, s, "a/c/0/1", 10)
	checkOutside(t, s, "b/x", 0)
	checkBelowValue(t, s, "a/c/0/1")
	checkDeleteBelowValue(t, ws, "a/c/0/1", "0123456789")
	if ls, ok := s.(ListableStore); ok {
		keys, err := ls.List(ctx, "a/")
		if err != nil || !slices.Equal(keys, []string{"a/c/0/1", "a/zarr.json"}) {
			t.Errorf("List = %v, %v", keys, err)
		}
		for prefix, want := range map[string][]string{
			"a/c": {"a/c/0/1"}, "a/c/0/1": {"a/c/0/1"}, "a/z": {"a/zarr.json"}, "z": {"zarr.json"},
			"a/c/0/1/": nil, "a/x": nil, "a//": nil, "missing/x": nil, "../": nil, "/a": nil,
		} {
			if keys, err := ls.List(ctx, prefix); err != nil || !slices.Equal(keys, want) {
				t.Errorf("List(%q) = %q, %v, want %q", prefix, keys, err, want)
			}
		}
		names, err := ls.ListDir(ctx, "")
		if err != nil || !slices.Equal(names, []string{"a", "b", "zarr.json"}) {
			t.Errorf("ListDir root = %v, %v", names, err)
		}
		names, err = ls.ListDir(ctx, "a/")
		if err != nil || !slices.Equal(names, []string{"c", "zarr.json"}) {
			t.Errorf("ListDir a/ = %v, %v", names, err)
		}
	}
	if err := ws.Delete(ctx, "a/c/0/1"); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.Get(ctx, "a/c/0/1", ByteRange{}); ok {
		t.Error("deleted key still present")
	}
	if err := ws.Delete(ctx, "never"); err != nil {
		t.Errorf("deleting a missing key: %v", err)
	}
	// Each store here can set a key only where it is absent.
	for _, v := range []string{"first", "second"} {
		if err := s.(SetIfNotExister).SetIfNotExists(ctx, "a/new", []byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	if got, ok, err := s.Get(ctx, "a/new", ByteRange{}); !ok || err != nil || string(got) != "first" {
		t.Errorf("SetIfNotExists twice: %q, %v, %v", got, ok, err)
	}
	if err := ws.Delete(ctx, "a/new"); err != nil {
		t.Fatal(err)
	}
}

// setIfNotExists keeps a stored value on stores without SetIfNotExists
// too.
func TestSetIfNotExistsFallback(t *testing.T) {
	ctx := context.Background()
	s := struct{ WritableStore }{NewMemoryStore()}
	for _, v := range []string{"first", "second"} {
		if err := setIfNotExists(ctx, s, "k", []byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	if got, _, _ := s.Get(ctx, "k", ByteRange{}); string(got) != "first" {
		t.Errorf("got %q", got)
	}
}

// LocalStore.SetIfNotExists keeps a stored file, leaves no temporary
// file behind, and works on file systems without hard links.
func TestLocalStoreSetIfNotExists(t *testing.T) {
	ctx := context.Background()
	defer func(link func(string, string) error) { linkFile = link }(linkFile)
	for _, links := range []bool{true, false} {
		if !links {
			linkFile = func(old, new string) error { return &os.LinkError{Op: "link", Old: old, New: new, Err: syscall.EPERM} }
		}
		dir := t.TempDir()
		s := NewLocalStore(dir)
		for _, v := range []string{"first", "second"} {
			if err := s.SetIfNotExists(ctx, "a/zarr.json", []byte(v)); err != nil {
				t.Fatal(err)
			}
		}
		if got, _, err := s.Get(ctx, "a/zarr.json", ByteRange{}); string(got) != "first" || err != nil {
			t.Errorf("links %v: got %q, %v", links, got, err)
		}
		if names, err := os.ReadDir(filepath.Join(dir, "a")); err != nil || len(names) != 1 {
			t.Errorf("links %v: files %v, %v", links, names, err)
		}
	}
	if err := NewLocalStoreReadOnly(t.TempDir()).SetIfNotExists(ctx, "k", nil); !errors.Is(err, ErrReadOnly) {
		t.Errorf("read-only store: %v", err)
	}
	if err := NewLocalStore(t.TempDir()).SetIfNotExists(ctx, "../k", nil); err == nil {
		t.Error("escaping key accepted")
	}
}

// checkOutside checks that ranges outside the value at key, of size
// bytes, are a *RangeError with ok true.
func checkOutside(t *testing.T, s Store, key string, size int64) {
	t.Helper()
	for _, r := range []ByteRange{{Offset: size + 1}, {Offset: size, Length: 1}, {Offset: size - 1, Length: 2}, {Offset: -size - 1}, {Offset: 1, Length: math.MaxInt64}, {Offset: math.MinInt64}} {
		_, ok, err := s.Get(context.Background(), key, r)
		var re *RangeError
		if !ok || !errors.As(err, &re) || *re != (RangeError{Range: r, Size: size}) || !errors.Is(err, ErrOutOfRange) {
			t.Errorf("Get(%s, %v) = %v, %v, want a RangeError in %d bytes", key, r, ok, err, size)
		}
	}
}

// checkBelowValue checks that nothing is below the value at key: keys
// through it are missing and listing it gives nothing, without errors
// (a file system reports "not a directory").
func checkBelowValue(t *testing.T, s Store, key string) {
	t.Helper()
	ctx := context.Background()
	for _, k := range []string{key + "/zarr.json", key + "/c/0"} {
		if _, ok, err := s.Get(ctx, k, ByteRange{}); ok || err != nil {
			t.Errorf("Get(%q) below a value: ok=%v err=%v", k, ok, err)
		}
	}
	if ls, ok := s.(ListableStore); ok {
		for _, p := range []string{key + "/", key + "/c/"} {
			if names, err := ls.ListDir(ctx, p); err != nil || len(names) != 0 {
				t.Errorf("ListDir(%q) below a value = %v, %v", p, names, err)
			}
		}
	}
}

// checkDeleteBelowValue checks that deleting keys below the value at key,
// which are missing, is not an error and keeps the value (#87).
func checkDeleteBelowValue(t *testing.T, s WritableStore, key, value string) {
	t.Helper()
	ctx := context.Background()
	for _, k := range []string{key + "/zarr.json", key + "/c/0"} {
		if err := s.Delete(ctx, k); err != nil {
			t.Errorf("Delete(%q) below a value: %v", k, err)
		}
	}
	if got, ok, err := s.Get(ctx, key, ByteRange{}); !ok || err != nil || string(got) != value {
		t.Errorf("after deleting below it, Get(%q) = %q, %v, %v", key, got, ok, err)
	}
}

func TestMemoryStore(t *testing.T) { storeContract(t, NewMemoryStore()) }

// WritableStore.Delete's contract is that deleting a missing key is not an
// error, and LocalStore reads a key below a file as missing (#87).
func TestLocalStoreDeleteBelowFile(t *testing.T) {
	ctx := context.Background()
	s := NewLocalStore(t.TempDir())
	if err := s.Set(ctx, "a", []byte("x")); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := s.Get(ctx, "a/b", ByteRange{}); ok || err != nil {
		t.Fatalf("Get(a/b) = %v, %v; want missing", ok, err)
	}
	for _, k := range []string{"a/b", "a/b/c"} {
		if err := s.Delete(ctx, k); err != nil {
			t.Errorf("Delete of the missing key %s: %v", k, err)
		}
	}
	if got, ok, err := s.Get(ctx, "a", ByteRange{}); !ok || err != nil || string(got) != "x" {
		t.Errorf("Get(a) = %q, %v, %v", got, ok, err)
	}
}

func TestLocalStore(t *testing.T) {
	dir := t.TempDir()
	storeContract(t, NewLocalStore(dir))
	checkBelowValue(t, NewFSStore(os.DirFS(dir)), "b/x")
	if keys, err := NewLocalStore(filepath.Join(dir, "zarr.json")).List(context.Background(), ""); err != nil || keys != nil {
		t.Errorf("List of a store that is a file = %q, %v", keys, err)
	}
	s := NewLocalStore(dir)
	if _, _, err := s.Get(context.Background(), "../x", ByteRange{}); err == nil {
		t.Error("escaping key accepted")
	}
	if err := NewLocalStoreReadOnly(dir).Set(context.Background(), "k", nil); err == nil {
		t.Error("read-only store wrote")
	}
}

func TestFSAndZipStores(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	zpath := filepath.Join(dir, "a.zip")
	z, err := CreateZipStore(zpath)
	if err != nil {
		t.Fatal(err)
	}
	a, err := CreateArray(ctx, z, "g/arr", ArraySpec{Shape: []uint64{5, 4}, ChunkShape: []uint64{2, 3}, DataType: "int32"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vals := make([]int32, 20)
	for i := range vals {
		vals[i] = int32(i * i)
	}
	data, _ := FromSlice([]uint64{5, 4}, vals)
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	zr, err := OpenZipStore(zpath)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	check := func(s Store) {
		t.Helper()
		arr, err := OpenArray(ctx, s, "g/arr", nil)
		if err != nil {
			t.Fatal(err)
		}
		got, err := arr.Get(ctx, SliceStep(0, 5, 2), Indices(3, 0))
		if err != nil {
			t.Fatal(err)
		}
		v, _ := got.Values()
		if !slices.Equal(v.([]int32), []int32{9, 0, 121, 64, 361, 256}) {
			t.Errorf("values = %v", v)
		}
		g, err := OpenGroup(ctx, s, "", nil)
		if err != nil {
			t.Fatal(err)
		}
		names, err := g.MemberNames(ctx)
		if err != nil || !slices.Equal(names, []string{"g"}) {
			t.Errorf("members = %v, %v", names, err)
		}
	}
	check(zr)
	// Unpack and read through os.DirFS.
	keys, _ := zr.List(ctx, "")
	for _, k := range keys {
		v, _, _ := zr.Get(ctx, k, ByteRange{})
		os.MkdirAll(filepath.Join(dir, "x", filepath.Dir(k)), 0o755)
		os.WriteFile(filepath.Join(dir, "x", k), v, 0o644)
	}
	check(NewFSStore(os.DirFS(filepath.Join(dir, "x"))))
}

func TestZipStoreWriteAndReopen(t *testing.T) {
	ctx := context.Background()
	zpath := filepath.Join(t.TempDir(), "s.zip")
	z, err := CreateZipStore(zpath)
	if err != nil {
		t.Fatal(err)
	}
	storeContract(t, z)
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	zr, err := OpenZipStore(zpath)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	if keys, err := zr.List(ctx, ""); err != nil || !slices.Equal(keys, []string{"a/zarr.json", "b/x", "zarr.json"}) {
		t.Errorf("reopened keys = %v, %v", keys, err)
	}
	checkBelowValue(t, zr, "b/x")
	if err := zr.Set(ctx, "k", nil); !errors.Is(err, ErrReadOnly) {
		t.Errorf("Set on a read archive: %v", err)
	}
	if err := zr.Delete(ctx, "zarr.json"); !errors.Is(err, ErrReadOnly) {
		t.Errorf("Delete on a read archive: %v", err)
	}
	if err := zr.SetIfNotExists(ctx, "k", nil); !errors.Is(err, ErrReadOnly) {
		t.Errorf("SetIfNotExists on a read archive: %v", err)
	}
	if _, err := OpenZipStore(filepath.Join(t.TempDir(), "missing.zip")); err == nil {
		t.Error("opened a missing archive")
	}
	if _, err := NewZipStoreReader(bytes.NewReader([]byte("not a zip")), 9); err == nil {
		t.Error("read an invalid archive")
	}
}

// TestZipStoreEntries reads stored and deflated entries, whole and in
// ranges, and checks how entry names map to keys.
// A closed ZipStore refuses every call with fs.ErrClosed, whether it was
// created to write an archive, opened from a file or read from an
// io.ReaderAt; closing it again returns what the first Close returned.
func TestZipStoreClosed(t *testing.T) {
	ctx := context.Background()
	zpath := filepath.Join(t.TempDir(), "a.zip")
	written, err := CreateZipStore(zpath)
	must(t, err)
	must(t, written.Set(ctx, "k", []byte("one")))
	must(t, written.Close())
	opened, err := OpenZipStore(zpath)
	must(t, err)
	must(t, opened.Close())
	data, err := os.ReadFile(zpath)
	must(t, err)
	reader, err := NewZipStoreReader(bytes.NewReader(data), int64(len(data)))
	must(t, err)
	must(t, reader.Close())
	for name, s := range map[string]*ZipStore{"written": written, "opened": opened, "reader": reader} {
		closed := func(what string, err error) {
			t.Helper()
			if !errors.Is(err, fs.ErrClosed) {
				t.Errorf("%s: %s after Close: %v", name, what, err)
			}
		}
		closed("Set", s.Set(ctx, "k", []byte("two")))
		closed("SetIfNotExists", s.SetIfNotExists(ctx, "new", []byte("two")))
		closed("Delete", s.Delete(ctx, "k"))
		for _, key := range []string{"k", "missing"} {
			_, _, err := s.Get(ctx, key, ByteRange{})
			closed("Get "+key, err)
		}
		_, err := s.List(ctx, "")
		closed("List", err)
		_, err = s.ListDir(ctx, "")
		closed("ListDir", err)
		if err := s.Close(); err != nil {
			t.Errorf("%s: second Close: %v", name, err)
		}
	}
	z, err := OpenZipStore(zpath)
	must(t, err)
	defer z.Close()
	if v, ok, err := z.Get(ctx, "k", ByteRange{}); string(v) != "one" || !ok || err != nil {
		t.Errorf("reopened: %q, %v, %v", v, ok, err)
	}
}

// CreateZipStore leaves a file at its path as it was until Close has
// written the whole archive beside it, and a Close that fails leaves it
// too.
func TestZipStoreReplace(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	zpath := filepath.Join(dir, "a.zip")
	create := func(path, v string) *ZipStore {
		t.Helper()
		z, err := CreateZipStore(path)
		must(t, err)
		must(t, z.Set(ctx, "k", []byte(v)))
		return z
	}
	stored := func() string {
		z, err := OpenZipStore(zpath)
		if err != nil {
			return err.Error()
		}
		defer z.Close()
		v, _, err := z.Get(ctx, "k", ByteRange{})
		if err != nil {
			return err.Error()
		}
		return string(v)
	}
	left := func(want ...string) {
		t.Helper()
		entries, err := os.ReadDir(dir)
		must(t, err)
		var names []string
		for _, e := range entries {
			name := e.Name()
			if isTempName(name) {
				name = "temporary"
			}
			names = append(names, name)
		}
		slices.Sort(names)
		if !slices.Equal(names, want) {
			t.Errorf("left %v, want %v", names, want)
		}
	}
	must(t, create(zpath, "one").Close())
	z := create(zpath, "two")
	if got := stored(); got != "one" {
		t.Errorf("before Close: %s", got)
	}
	left("a.zip", "temporary")
	must(t, z.Close())
	if got := stored(); got != "two" {
		t.Errorf("after Close: %s", got)
	}
	left("a.zip")
	if fi, err := os.Stat(zpath); err != nil {
		t.Error(err)
	} else if runtime.GOOS != "windows" && fi.Mode().Perm() != 0o644 {
		t.Errorf("archive mode %v", fi.Mode())
	}

	// Writing the archive fails: the old one stays, and the temporary
	// file is removed.
	z = create(zpath, "three")
	z.out.Close()
	if err := z.Close(); err == nil {
		t.Error("Close writing to a closed file succeeded")
	}
	if got := stored(); got != "two" {
		t.Errorf("after a failed Close: %s", got)
	}
	left("a.zip")

	// A directory at the path: refused at once, or by Close if it
	// appears later, leaving no temporary file.
	busy := filepath.Join(dir, "busy.zip")
	must(t, os.MkdirAll(filepath.Join(busy, "x"), 0o755))
	if _, err := CreateZipStore(busy); err == nil {
		t.Error("CreateZipStore over a directory accepted")
	}
	left("a.zip", "busy.zip")
	late := filepath.Join(dir, "late.zip")
	z = create(late, "one")
	must(t, os.MkdirAll(filepath.Join(late, "x"), 0o755))
	if err := z.Close(); err == nil {
		t.Error("Close over a directory succeeded")
	}
	left("a.zip", "busy.zip", "late.zip")
}

// Close waits for writes in progress: each write either is in the archive
// or fails with fs.ErrClosed.
func TestZipStoreCloseWhileWriting(t *testing.T) {
	ctx := context.Background()
	zpath := filepath.Join(t.TempDir(), "a.zip")
	z, err := CreateZipStore(zpath)
	must(t, err)
	var writes atomic.Int64
	var wg sync.WaitGroup
	done := make([][]string, 8)
	for w := range done {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 20000 {
				key := fmt.Sprintf("w%d/%d", w, i)
				err := z.Set(ctx, key, []byte(key))
				if errors.Is(err, fs.ErrClosed) {
					return
				}
				if err != nil {
					t.Error(err)
					return
				}
				done[w] = append(done[w], key)
				writes.Add(1)
			}
		}()
	}
	for writes.Load() < 1000 {
		runtime.Gosched()
	}
	must(t, z.Close())
	wg.Wait()
	var want []string
	for _, keys := range done {
		want = append(want, keys...)
	}
	slices.Sort(want)
	r, err := OpenZipStore(zpath)
	must(t, err)
	defer r.Close()
	if got, err := r.List(ctx, ""); err != nil || !slices.Equal(got, want) {
		t.Errorf("the archive holds %d keys (%v), %d writes succeeded", len(got), err, len(want))
	}
}

func TestZipStoreEntries(t *testing.T) {
	ctx := context.Background()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, e := range []struct {
		name   string
		method uint16
		data   string
	}{
		{"stored", zip.Store, "0123456789"},
		{"a/deflated", zip.Deflate, "0123456789"},
		{"dir/", zip.Store, ""},
		{"/lead", zip.Store, "x"},
		{"dup", zip.Store, "first"},
		{"dup", zip.Store, "second"},
	} {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: e.name, Method: e.method})
		if err != nil {
			t.Fatal(err)
		}
		io.WriteString(w, e.data)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	z, err := NewZipStoreReader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"stored", "a/deflated"} {
		for _, tc := range []struct {
			r    ByteRange
			want string
		}{{ByteRange{}, "0123456789"}, {ByteRange{Offset: 3, Length: 4}, "3456"}, {ByteRange{Offset: 7}, "789"}, {ByteRange{Offset: -2}, "89"}, {ByteRange{Offset: 10}, ""}} {
			got, ok, err := z.Get(ctx, key, tc.r)
			if err != nil || !ok || string(got) != tc.want {
				t.Errorf("Get(%s, %v) = %q, %v, %v", key, tc.r, got, ok, err)
			}
		}
		checkOutside(t, z, key, 10)
	}
	if got, _, _ := z.Get(ctx, "lead", ByteRange{}); string(got) != "x" {
		t.Errorf("leading slash: %q", got)
	}
	if got, _, _ := z.Get(ctx, "dup", ByteRange{}); string(got) != "second" {
		t.Errorf("duplicate entry: %q", got)
	}
	if _, ok, err := z.Get(ctx, "dir", ByteRange{}); ok || err != nil {
		t.Errorf("directory entry: ok=%v err=%v", ok, err)
	}
	if keys, _ := z.List(ctx, ""); !slices.Equal(keys, []string{"a/deflated", "dup", "lead", "stored"}) {
		t.Errorf("List = %v", keys)
	}
	if names, _ := z.ListDir(ctx, ""); !slices.Equal(names, []string{"a", "dup", "lead", "stored"}) {
		t.Errorf("ListDir = %v", names)
	}
	if names, _ := z.ListDir(ctx, "a/"); !slices.Equal(names, []string{"deflated"}) {
		t.Errorf("ListDir a/ = %v", names)
	}
}

// noReadAt hides io.ReaderAt from an FS's files.
type noReadAt struct{ fs.FS }

func (f noReadAt) Open(name string) (fs.File, error) {
	file, err := f.FS.Open(name)
	return struct{ fs.File }{file}, err
}

func TestFSStore(t *testing.T) {
	ctx := context.Background()
	fsys := fstest.MapFS{
		"zarr.json":   {Data: []byte("{}")},
		"a/zarr.json": {Data: []byte("{}")},
		"a/c/0/1":     {Data: []byte("0123456789")},
		"b/x":         {Data: []byte{}},
	}
	s := NewFSStore(fsys)
	if keys, err := s.List(ctx, ""); err != nil || !slices.Equal(keys, []string{"a/c/0/1", "a/zarr.json", "b/x", "zarr.json"}) {
		t.Errorf("List = %v, %v", keys, err)
	}
	if keys, err := s.List(ctx, "a/"); err != nil || !slices.Equal(keys, []string{"a/c/0/1", "a/zarr.json"}) {
		t.Errorf("List a/ = %v, %v", keys, err)
	}
	for prefix, want := range map[string][]string{
		"a/c": {"a/c/0/1"}, "a/c/0/1": {"a/c/0/1"}, "a/z": {"a/zarr.json"}, "z": {"zarr.json"},
		"a/c/0/1/": nil, "a/x": nil, "a//": nil, "missing/x": nil, "../": nil, "/a": nil,
	} {
		if keys, err := s.List(ctx, prefix); err != nil || !slices.Equal(keys, want) {
			t.Errorf("List(%q) = %q, %v, want %q", prefix, keys, err, want)
		}
	}
	if names, err := s.ListDir(ctx, ""); err != nil || !slices.Equal(names, []string{"a", "b", "zarr.json"}) {
		t.Errorf("ListDir = %v, %v", names, err)
	}
	if names, err := s.ListDir(ctx, "a/c/"); err != nil || !slices.Equal(names, []string{"0"}) {
		t.Errorf("ListDir a/c/ = %v, %v", names, err)
	}
	if names, err := s.ListDir(ctx, "missing/"); err != nil || names != nil {
		t.Errorf("ListDir missing/ = %v, %v", names, err)
	}
	// Ranges with and without io.ReaderAt.
	for _, st := range []*FSStore{s, NewFSStore(noReadAt{fsys})} {
		for _, tc := range []struct {
			r    ByteRange
			want string
		}{{ByteRange{}, "0123456789"}, {ByteRange{Offset: 3, Length: 4}, "3456"}, {ByteRange{Offset: -2}, "89"}} {
			got, ok, err := st.Get(ctx, "a/c/0/1", tc.r)
			if err != nil || !ok || string(got) != tc.want {
				t.Errorf("Get(%v) = %q, %v, %v", tc.r, got, ok, err)
			}
		}
		checkOutside(t, st, "a/c/0/1", 10)
	}
	for _, key := range []string{"missing", "a", "../x", "/zarr.json", ""} {
		if _, ok, err := s.Get(ctx, key, ByteRange{}); ok || err != nil {
			t.Errorf("Get(%q): ok=%v err=%v", key, ok, err)
		}
	}
}

func TestLocalStoreEdges(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s := NewLocalStore(filepath.Join(dir, "root"))
	if s.Root() != filepath.Join(dir, "root") {
		t.Errorf("Root = %q", s.Root())
	}
	// Nothing written yet: the directory does not exist.
	if keys, err := s.List(ctx, ""); err != nil || keys != nil {
		t.Errorf("List before writing = %v, %v", keys, err)
	}
	if names, err := s.ListDir(ctx, ""); err != nil || names != nil {
		t.Errorf("ListDir before writing = %v, %v", names, err)
	}
	for _, k := range []string{"a/zarr.json", "a/c/0", "a/c/1", "b"} {
		if err := s.Set(ctx, k, []byte(k)); err != nil {
			t.Fatal(err)
		}
	}
	// The files interrupted writes leave behind are not keys, and no key
	// may be named like them. Other names are keys, even those of earlier
	// versions' temporary files (".zarr.json.tmp123"), which were left out.
	os.WriteFile(filepath.Join(s.Root(), "a", tempPrefix+"123"), nil, 0o644)
	os.WriteFile(filepath.Join(s.Root(), "a", ".zarr.json.tmp123"), nil, 0o644)
	if err := s.Set(ctx, "a/.part.tmp-0", nil); err != nil {
		t.Fatal(err)
	}
	if keys, _ := s.List(ctx, ""); !slices.Equal(keys, []string{"a/.part.tmp-0", "a/.zarr.json.tmp123", "a/c/0", "a/c/1", "a/zarr.json", "b"}) {
		t.Errorf("List = %v", keys)
	}
	if names, _ := s.ListDir(ctx, "a/"); !slices.Equal(names, []string{".part.tmp-0", ".zarr.json.tmp123", "c", "zarr.json"}) {
		t.Errorf("ListDir a/ = %v", names)
	}
	for _, k := range []string{tempPrefix + "1", "a/" + tempPrefix + "123", "a/" + tempPrefix + "x/0"} {
		if _, ok, err := s.Get(ctx, k, ByteRange{}); ok || err == nil {
			t.Errorf("Get(%q): ok=%v err=%v", k, ok, err)
		}
	}
	if _, ok, err := s.Get(ctx, "a/c", ByteRange{}); ok || err != nil {
		t.Errorf("Get(directory): ok=%v err=%v", ok, err)
	}
	if _, ok, err := s.Get(ctx, "b", ByteRange{Offset: 5}); err == nil || !ok {
		t.Errorf("out of range: ok=%v err=%v", ok, err)
	}
	for _, bad := range []string{"/abs", "a//b", "a/./b", "a/../b", `a\b`, tempPrefix + "1", "a/" + tempPrefix + "x/0"} {
		if err := s.Set(ctx, bad, nil); err == nil {
			t.Errorf("Set(%q) accepted", bad)
		}
		if err := s.Delete(ctx, bad); err == nil {
			t.Errorf("Delete(%q) accepted", bad)
		}
	}
	// Temporary names do not grow with the key, so a name as long as the
	// file system allows (255 bytes) can be written.
	long := "l/" + strings.Repeat("x", 255)
	if err := s.Set(ctx, long, []byte("v")); err != nil {
		t.Error(err)
	} else if v, ok, err := s.Get(ctx, long, ByteRange{}); !ok || err != nil || string(v) != "v" {
		t.Errorf("Get(long) = %q, %v, %v", v, ok, err)
	}
	if err := s.Delete(ctx, "l"); err != nil {
		t.Fatal(err)
	}
	// Deleting a directory removes everything below it, as zarr-python does.
	if err := s.Delete(ctx, "a/c"); err != nil {
		t.Fatal(err)
	}
	if keys, _ := s.List(ctx, ""); !slices.Equal(keys, []string{"a/.part.tmp-0", "a/.zarr.json.tmp123", "a/zarr.json", "b"}) {
		t.Errorf("after deleting a/c: %v", keys)
	}
	if err := NewLocalStoreReadOnly(s.Root()).Delete(ctx, "b"); !errors.Is(err, ErrReadOnly) {
		t.Errorf("read-only Delete: %v", err)
	}
	if _, ok, _ := s.Get(ctx, "b", ByteRange{}); !ok {
		t.Error("read-only store deleted b")
	}
}

// Overwrite deletes every chunk, whatever its name: chunks named like
// earlier versions' temporary files (".part.tmp-0") were left out of
// listings, so they outlived the array and became the new one's values.
func TestLocalStoreOverwrite(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	spec := ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{1}, DataType: "uint8",
		ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: ".part.tmp-{0}"}}
	a, err := CreateArray(ctx, NewLocalStore(dir), "a", spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	sevens, _ := FromSlice([]uint64{2}, []uint8{7, 7})
	if err := a.Set(ctx, sevens); err != nil {
		t.Fatal(err)
	}
	if keys, _ := NewLocalStore(dir).List(ctx, ""); !slices.Equal(keys, []string{"a/.part.tmp-0", "a/.part.tmp-1", "a/zarr.json", "zarr.json"}) {
		t.Errorf("List = %v", keys)
	}
	if _, err := CreateArray(ctx, NewLocalStore(dir), "a", spec, &CreateOptions{Overwrite: true}); err != nil {
		t.Fatal(err)
	}
	s := NewLocalStore(dir)
	if keys, _ := s.List(ctx, ""); !slices.Equal(keys, []string{"a/zarr.json", "zarr.json"}) {
		t.Errorf("after overwriting: %v", keys)
	}
	a, err = OpenArray(ctx, s, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := a.ReadAll(ctx); err != nil || !slices.Equal(got.Data, []byte{0, 0}) {
		t.Errorf("new array reads %v, %v", got, err)
	}
}

// filesBelow returns every file and symbolic link below dir, which may be a
// link itself.
func filesBelow(t *testing.T, dir string) []string {
	t.Helper()
	dir += string(filepath.Separator)
	var out []string
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(dir, p)
		out = append(out, filepath.ToSlash(rel))
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// Overwrite clears an array that is reached through a symbolic link. It
// removes links below the array and keeps what they point to. An array that
// is itself a link is refused before anything is deleted. The files left are
// those that zarr-python 3.4.1 leaves, except that it refuses the array at
// the root of a store whose directory is a link. List used to find nothing
// behind a link, so the chunks stayed and the new array read them.
func TestLocalStoreLinks(t *testing.T) {
	ctx := context.Background()
	spec := ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "uint8"}
	array := []string{"c/0", "c/1", "zarr.json"}
	for _, tc := range []struct {
		name, path string
		move       string   // moved to out/x, with a link to it in its place
		link, to   string   // a link added below the array
		list       []string // the keys listed below the array
		out        []string // what is left in out
		refused    bool
	}{
		{name: "store", path: "a", move: "store", list: array, out: []string{"x/a/zarr.json", "x/zarr.json"}},
		{name: "store of one array", path: "", move: "store", list: array, out: []string{"x/zarr.json"}},
		{name: "group", path: "g/a", move: "store/g", list: array, out: []string{"x/a/zarr.json", "x/zarr.json"}},
		{name: "array", path: "a", move: "store/a", list: array, out: []string{"x/c/0", "x/c/1", "x/zarr.json"}, refused: true},
		{name: "chunk directory", path: "a", move: "store/a/c", list: []string{"c", "zarr.json"}, out: []string{"x/0", "x/1"}},
		{name: "chunk", path: "a", move: "store/a/c/0", list: array, out: []string{"x"}},
		{name: "metadata", path: "a", move: "store/a/zarr.json", list: array, out: []string{"x"}},
		{name: "parent", path: "a", link: "l", to: "..", list: []string{"c/0", "c/1", "l", "zarr.json"}},
		{name: "itself", path: "a", link: "l", to: "l", list: []string{"c/0", "c/1", "l", "zarr.json"}},
		{name: "nothing", path: "a", link: "c/2", to: "gone", list: []string{"c/0", "c/1", "c/2", "zarr.json"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			root, out := filepath.Join(dir, "store"), filepath.Join(dir, "out")
			s := NewLocalStore(root)
			a, err := CreateArray(ctx, s, tc.path, spec, nil)
			if err != nil {
				t.Fatal(err)
			}
			old, _ := FromSlice([]uint64{4}, []uint8{1, 2, 3, 4})
			if err := a.Set(ctx, old); err != nil {
				t.Fatal(err)
			}
			if err := os.Mkdir(out, 0o755); err != nil {
				t.Fatal(err)
			}
			link, to := filepath.Join(root, tc.path, tc.link), tc.to
			if tc.move != "" {
				link, to = filepath.Join(dir, tc.move), filepath.Join(out, "x")
				if err := os.Rename(link, to); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.Symlink(to, link); err != nil {
				t.Skip(err)
			}

			prefix, want := "", slices.Clone(tc.list)
			if tc.path != "" {
				prefix = tc.path + "/"
			}
			for i := range want {
				want[i] = prefix + want[i]
			}
			for name, s := range map[string]ListableStore{"LocalStore": s, "FSStore": NewFSStore(os.DirFS(root))} {
				if keys, err := s.List(ctx, prefix); err != nil || !slices.Equal(keys, want) {
					t.Errorf("%s: List(%q) = %q, %v, want %q", name, prefix, keys, err, want)
				}
			}

			before := filesBelow(t, root)
			values := []uint8{0, 0, 0, 0}
			_, err = CreateArray(ctx, s, tc.path, spec, &CreateOptions{Overwrite: true})
			if tc.refused {
				values = old.Data
				if err == nil {
					t.Error("not refused")
				}
				if after := filesBelow(t, root); !slices.Equal(after, before) {
					t.Errorf("refused, but the store holds %q, before %q", after, before)
				}
			} else if err != nil {
				t.Fatal(err)
			} else if keys := filesBelow(t, filepath.Join(root, tc.path)); !slices.Equal(keys, []string{"zarr.json"}) {
				t.Errorf("left in the array: %q", keys)
			}
			if tc.move != "" {
				if left := filesBelow(t, out); !slices.Equal(left, tc.out) {
					t.Errorf("left behind the link: %q, want %q", left, tc.out)
				}
			}
			if a, err = OpenArray(ctx, s, tc.path, nil); err != nil {
				t.Fatal(err)
			}
			if got, err := a.ReadAll(ctx); err != nil || !slices.Equal(got.Data, values) {
				t.Errorf("the array reads %v, %v, want %v", got, err, values)
			}
		})
	}
}

// NewLocalStore("") is a store in the current directory. List and ListDir
// found nothing there.
func TestLocalStoreCurrentDirectory(t *testing.T) {
	ctx := context.Background()
	t.Chdir(t.TempDir())
	s := NewLocalStore("")
	for _, k := range []string{"a/c/0", "a/zarr.json"} {
		if err := s.Set(ctx, k, nil); err != nil {
			t.Fatal(err)
		}
	}
	for _, prefix := range []string{"", "a", "a/"} {
		if keys, err := s.List(ctx, prefix); err != nil || !slices.Equal(keys, []string{"a/c/0", "a/zarr.json"}) {
			t.Errorf("List(%q) = %q, %v", prefix, keys, err)
		}
	}
	if names, err := s.ListDir(ctx, ""); err != nil || !slices.Equal(names, []string{"a"}) {
		t.Errorf("ListDir = %q, %v", names, err)
	}
}

func TestByteRange(t *testing.T) {
	for _, tc := range []struct {
		r    ByteRange
		str  string
		full bool
		want string // of "0123456789"; "!" for an error
	}{
		{ByteRange{}, "all", true, "0123456789"},
		{ByteRange{Offset: 2}, "bytes 2-", false, "23456789"},
		{ByteRange{Offset: 2, Length: 3}, "bytes 2-4", false, "234"},
		{ByteRange{Offset: -3}, "last 3 bytes", false, "789"},
		{ByteRange{Offset: -3, Length: 1}, "last 3 bytes", false, "789"},
		{ByteRange{Offset: 10}, "bytes 10-", false, ""},
		{ByteRange{Offset: 11}, "bytes 11-", false, "!"},
		{ByteRange{Offset: 8, Length: 3}, "bytes 8-10", false, "!"},
		{ByteRange{Offset: -11}, "last 11 bytes", false, "!"},
		{ByteRange{Offset: 1, Length: math.MaxInt64}, fmt.Sprintf("bytes 1-%d", int64(math.MaxInt64)), false, "!"},
	} {
		if s := tc.r.String(); s != tc.str {
			t.Errorf("%#v.String() = %q, want %q", tc.r, s, tc.str)
		}
		if tc.r.IsFull() != tc.full {
			t.Errorf("%#v.IsFull() = %v", tc.r, !tc.full)
		}
		got, err := tc.r.Slice([]byte("0123456789"))
		var re *RangeError
		if tc.want == "!" {
			if !errors.As(err, &re) || *re != (RangeError{Range: tc.r, Size: 10}) {
				t.Errorf("%v: %q, %v, want a RangeError", tc.r, got, err)
			}
		} else if err != nil || string(got) != tc.want {
			t.Errorf("%v: %q, %v", tc.r, got, err)
		}
	}
	for _, tc := range []struct {
		err  RangeError
		want string
	}{
		{RangeError{ByteRange{Offset: 8, Length: 3}, 10}, "zarr: bytes 8-10 outside a value of 10 bytes"},
		{RangeError{ByteRange{Offset: -11}, 10}, "zarr: suffix of 11 bytes from a value of 10 bytes"},
		{RangeError{ByteRange{Offset: 20}, -1}, "zarr: bytes 20- outside a value"},
	} {
		if got := tc.err.Error(); got != tc.want {
			t.Errorf("%#v: %q, want %q", tc.err, got, tc.want)
		}
	}
}

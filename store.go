package zarr

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
)

// ByteRange selects part of a stored value. The zero value selects all of it.
type ByteRange struct {
	// Offset is the first byte. A negative Offset selects the last
	// -Offset bytes (a suffix), and Length is then ignored.
	Offset int64
	// Length is the number of bytes from Offset; 0 means to the end.
	Length int64
}

// IsFull reports whether r selects the whole value.
func (r ByteRange) IsFull() bool { return r.Offset == 0 && r.Length == 0 }

func (r ByteRange) String() string {
	switch {
	case r.IsFull():
		return "all"
	case r.Offset < 0:
		return fmt.Sprintf("last %d bytes", -r.Offset)
	case r.Length == 0:
		return fmt.Sprintf("bytes %d-", r.Offset)
	}
	return fmt.Sprintf("bytes %d-%d", r.Offset, r.Offset+r.Length-1)
}

// resolve returns [start, end) of the range in a value of the given size.
func (r ByteRange) resolve(size int64) (int64, int64, error) {
	b, err := r.bounds(size)
	return b[0], b[1], err
}

func (r ByteRange) bounds(size int64) ([2]int64, error) {
	if r.Offset < 0 {
		if r.Offset < -size {
			return [2]int64{}, &RangeError{Range: r, Size: size}
		}
		return [2]int64{size + r.Offset, size}, nil
	}
	end := size
	if r.Length > 0 {
		end = r.Offset + r.Length
	}
	if r.Offset > size || end > size || end < r.Offset {
		return [2]int64{}, &RangeError{Range: r, Size: size}
	}
	return [2]int64{r.Offset, end}, nil
}

// RangeError reports a byte range that does not lie inside a value: one
// that starts or ends past the value's end, or a suffix longer than the
// value. The key exists, so Get returns it with ok true. Every RangeError
// matches ErrOutOfRange (errors.Is), which tells a range past the end from
// a read that failed.
type RangeError struct {
	Range ByteRange
	// Size is the value's size in bytes, or -1 if the store does not know
	// it.
	Size int64
}

// ErrOutOfRange matches every *RangeError (errors.Is).
var ErrOutOfRange = errors.New("zarr: range outside a value")

func (e *RangeError) Error() string {
	value := "a value"
	if e.Size >= 0 {
		value = fmt.Sprintf("a value of %d bytes", e.Size)
	}
	if e.Range.Offset < 0 {
		return fmt.Sprintf("zarr: suffix of %d bytes from %s", -e.Range.Offset, value)
	}
	return fmt.Sprintf("zarr: %v outside %s", e.Range, value)
}

// Is reports whether target is ErrOutOfRange.
func (e *RangeError) Is(target error) bool { return target == ErrOutOfRange }

// Slice returns the bytes of r in data, or a *RangeError if r does not
// lie inside data.
func (r ByteRange) Slice(data []byte) ([]byte, error) {
	s, e, err := r.resolve(int64(len(data)))
	if err != nil {
		return nil, err
	}
	return data[s:e], nil
}

// readRange reads r of the size bytes at off in ra. Fewer bytes than
// that (a file truncated since its size was read) is an error, not
// zero padding.
func readRange(ra io.ReaderAt, off, size int64, r ByteRange) ([]byte, error) {
	start, end, err := r.resolve(size)
	if err != nil {
		return nil, err
	}
	buf := make([]byte, end-start)
	if n, err := ra.ReadAt(buf, off+start); n < len(buf) {
		if err == nil || err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, err
	}
	return buf, nil
}

// Store holds a Zarr hierarchy as keys and values. Keys are "/"-separated
// paths without a leading slash ("zarr.json", "a/b/c/0/1"). Stores must be
// safe for concurrent use; arrays never modify the bytes Get returns.
type Store interface {
	// Get returns the bytes of key in r. ok is false if the key does not
	// exist. A range that does not lie inside the value is an error that
	// is or wraps a *RangeError, with ok true, as from the stores in this
	// module. What else the store knows about the value, it can tell with
	// ReportValue.
	Get(ctx context.Context, key string, r ByteRange) (data []byte, ok bool, err error)
}

// ValueInfo is what a store may know about a stored value besides its bytes.
type ValueInfo struct {
	// Version names the content of the value: reads that report the same
	// version are of the same content, as with a strong ETag of HTTP. If a
	// value can never change, any constant will do. Empty means unknown.
	Version string
	// Size is the size of the whole value in bytes. Zero means unknown.
	// Reads of a part of an uncompressed chunk need it to notice a chunk of
	// the wrong size without reading all of it.
	Size int64
}

// ReportValue describes the value that a call of a Store's Get, or a
// ChunkSource's GetChunk, returns bytes of. The method passes the context it
// was called with, before it returns. Reporting is optional: a size can save
// reading whole chunks, and a version can save requests (see
// Options.ShardIndexCacheBytes). A store that wraps another has nothing to do
// but pass its context on. If a call reports different sizes or versions,
// they do not count.
func ReportValue(ctx context.Context, info ValueInfo) {
	if r, ok := ctx.Value(valueReportKey{}).(*valueReport); ok {
		r.mu.Lock()
		defer r.mu.Unlock()
		r.version.add(info.Version)
		r.size.add(info.Size)
	}
}

// valueReport is what a call of a store reported.
type valueReport struct {
	mu      sync.Mutex
	version agreed[string]
	size    agreed[int64]
}

type valueReportKey struct{}

// expectReport returns the context for one call of a store, and a function
// that returns what the call reported.
func expectReport(ctx context.Context) (context.Context, func() ValueInfo) {
	r := &valueReport{}
	return context.WithValue(ctx, valueReportKey{}, r), func() ValueInfo {
		r.mu.Lock()
		defer r.mu.Unlock()
		return ValueInfo{Version: r.version.get(), Size: r.size.get()}
	}
}

// agreed is the value that all reports of one name.
type agreed[T comparable] struct {
	value  T // the zero value if there was none
	differ bool
}

func (a *agreed[T]) add(v T) {
	var none T
	if v == none {
		return
	}
	a.differ = a.differ || a.value != none && a.value != v
	a.value = v
}

func (a *agreed[T]) get() T {
	if a.differ {
		var none T
		return none
	}
	return a.value
}

// WritableStore is a Store that can be modified.
type WritableStore interface {
	Store
	Set(ctx context.Context, key string, value []byte) error
	// Delete removes a key; deleting a missing key is not an error.
	Delete(ctx context.Context, key string) error
}

// DirDeleter is a WritableStore that clears a path its own way, as
// zarr-python's stores do with delete_dir. Creating a node with Overwrite
// calls DeleteDir with the node's path ("" for the root, otherwise without
// a trailing slash) in place of deleting the node's metadata and then
// every key below the path. Icechunk's store, for one, deletes the node at
// the path with everything below it, and nothing where no node is.
type DirDeleter interface {
	WritableStore
	DeleteDir(ctx context.Context, prefix string) error
}

// SetIfNotExister is a WritableStore that can store a value only where
// its key has none, as zarr-python's stores do with set_if_not_exists.
// SetIfNotExists stores value under key if the key is absent, and
// otherwise keeps the stored value; it returns nil either way. Checking
// for the key and storing the value must be one step, with respect to
// other calls on the store. Creating a node stores the parent groups it
// creates with SetIfNotExists, so that a parent another caller creates at
// the same time is kept; with other stores it reads the key first, which
// a concurrent writer can still race.
type SetIfNotExister interface {
	WritableStore
	SetIfNotExists(ctx context.Context, key string, value []byte) error
}

// setIfNotExists stores value under key unless the key has a value: in
// one step if the store can (SetIfNotExister), else after reading the key.
func setIfNotExists(ctx context.Context, store WritableStore, key string, value []byte) error {
	if s, ok := store.(SetIfNotExister); ok {
		return s.SetIfNotExists(ctx, key, value)
	}
	if _, ok, err := store.Get(ctx, key, ByteRange{}); err != nil || ok {
		return err
	}
	return store.Set(ctx, key, value)
}

// ListableStore is a Store that can enumerate its keys.
type ListableStore interface {
	Store
	// List returns all keys starting with prefix, sorted.
	List(ctx context.Context, prefix string) ([]string, error)
	// ListDir returns the names directly below prefix (a key prefix
	// ending in "/", or "" for the root): keys and "directories", sorted.
	ListDir(ctx context.Context, prefix string) ([]string, error)
}

// ErrReadOnly is returned when writing through a read-only store or array.
var ErrReadOnly = errors.New("zarr: read-only")

// joinKey joins path components, ignoring empty ones.
func joinKey(parts ...string) string {
	var out []string
	for _, p := range parts {
		p = strings.Trim(p, "/")
		if p != "" {
			out = append(out, p)
		}
	}
	return strings.Join(out, "/")
}

// normalizePath cleans a node path: no leading or trailing slashes.
func normalizePath(p string) (string, error) {
	p = strings.Trim(p, "/")
	if p == "" {
		return "", nil
	}
	for _, part := range strings.Split(p, "/") {
		if part == "" || part == "." || part == ".." {
			return "", fmt.Errorf("zarr: invalid node path %q", p)
		}
	}
	return p, nil
}

// listDirFromList implements ListDir on top of List.
func listDirFromList(keys []string, prefix string) []string {
	seen := map[string]bool{}
	var out []string
	for _, k := range keys {
		rest, ok := strings.CutPrefix(k, prefix)
		if !ok || rest == "" {
			continue
		}
		name, _, _ := strings.Cut(rest, "/")
		if !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	slices.Sort(out)
	return out
}

// ---------------------------------------------------------------------------
// MemoryStore

// MemoryStore is an in-memory store, safe for concurrent use.
type MemoryStore struct {
	mu   sync.RWMutex
	data map[string][]byte
}

// NewMemoryStore returns an empty in-memory store.
func NewMemoryStore() *MemoryStore { return &MemoryStore{data: map[string][]byte{}} }

func (m *MemoryStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	v, ok := m.data[key]
	if !ok {
		return nil, false, nil
	}
	ReportValue(ctx, ValueInfo{Size: int64(len(v))})
	b, err := r.Slice(v)
	if err != nil {
		return nil, true, err
	}
	return slices.Clone(b), true, nil
}

func (m *MemoryStore) Set(_ context.Context, key string, value []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.data[key] = slices.Clone(value)
	return nil
}

// SetIfNotExists stores value under key unless the key has a value, which
// it keeps.
func (m *MemoryStore) SetIfNotExists(_ context.Context, key string, value []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.data[key]; !ok {
		m.data[key] = slices.Clone(value)
	}
	return nil
}

func (m *MemoryStore) Delete(_ context.Context, key string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.data, key)
	return nil
}

func (m *MemoryStore) List(_ context.Context, prefix string) ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var out []string
	for k := range m.data {
		if strings.HasPrefix(k, prefix) {
			out = append(out, k)
		}
	}
	slices.Sort(out)
	return out, nil
}

func (m *MemoryStore) ListDir(ctx context.Context, prefix string) ([]string, error) {
	keys, err := m.List(ctx, prefix)
	if err != nil {
		return nil, err
	}
	return listDirFromList(keys, prefix), nil
}

// ---------------------------------------------------------------------------
// Chunks from a store

// ChunkSource supplies the encoded bytes of an array's chunks (for sharded
// arrays: of its shards), addressed by chunk grid coordinates. Arrays call
// it from several goroutines at once, so it must be safe for concurrent
// use. Arrays never modify the bytes it returns, and copy what they read from
// them, so it can hand out bytes that it holds, as a cache or a memory-mapped
// file does.
type ChunkSource interface {
	// GetChunk returns the bytes in r of the chunk at coords. ok is false
	// if the chunk was never written, in which case readers use the fill
	// value. A range that does not lie inside the chunk is an error that is
	// or wraps a *RangeError, as from Store.Get. If a source cannot return a
	// part of a chunk, an error that wraps errors.ErrUnsupported makes reads
	// of uncompressed chunks ask for the whole chunk.
	GetChunk(ctx context.Context, coords []uint64, r ByteRange) (data []byte, ok bool, err error)
}

// ChunkWriter is a ChunkSource that also stores chunks; writing an array
// needs one.
type ChunkWriter interface {
	ChunkSource
	// SetChunk stores the encoded bytes of a chunk.
	SetChunk(ctx context.Context, coords []uint64, data []byte) error
	// DeleteChunk removes a chunk, so readers see the fill value.
	DeleteChunk(ctx context.Context, coords []uint64) error
}

// StoreChunks returns a ChunkSource (a ChunkWriter if store is writable)
// for the array at path whose chunk keys follow enc.
func StoreChunks(store Store, path string, enc ChunkKeyEncoding) ChunkSource {
	sc := storeChunks{store: store, path: path, enc: enc}
	if _, ok := store.(WritableStore); ok {
		return writableStoreChunks{sc}
	}
	return sc
}

type storeChunks struct {
	store Store
	path  string
	enc   ChunkKeyEncoding
}

func (s storeChunks) key(coords []uint64) (string, error) {
	k := s.enc.Key(coords)
	if k == "" {
		return "", fmt.Errorf("zarr: chunk key encoding %q has no key for chunk %v", s.enc.Name, coords)
	}
	return joinKey(s.path, k), nil
}

func (s storeChunks) GetChunk(ctx context.Context, coords []uint64, r ByteRange) ([]byte, bool, error) {
	k, err := s.key(coords)
	if err != nil {
		return nil, false, err
	}
	return s.store.Get(ctx, k, r)
}

type writableStoreChunks struct{ storeChunks }

func (s writableStoreChunks) SetChunk(ctx context.Context, coords []uint64, data []byte) error {
	k, err := s.key(coords)
	if err != nil {
		return err
	}
	return s.store.(WritableStore).Set(ctx, k, data)
}

func (s writableStoreChunks) DeleteChunk(ctx context.Context, coords []uint64) error {
	k, err := s.key(coords)
	if err != nil {
		return err
	}
	return s.store.(WritableStore).Delete(ctx, k)
}

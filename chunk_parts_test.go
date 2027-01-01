package zarr

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// partStore counts the calls and bytes that reads take. get, if set, answers
// in place of the MemoryStore, which tells the size of each value.
type partStore struct {
	*MemoryStore
	get          func(ctx context.Context, key string, r ByteRange) ([]byte, bool, error)
	calls, bytes int
}

func (s *partStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	get := s.MemoryStore.Get
	if s.get != nil {
		get = s.get
	}
	b, ok, err := get(ctx, key, r)
	s.calls++
	s.bytes += len(b)
	return b, ok, err
}

// rawArray returns a side x side int32 array of one chunk that counts from 0,
// with the given codecs, and its store with the counters at 0.
func rawArray(t *testing.T, side uint64, codecs ...CodecSpec) (*Array, *partStore) {
	t.Helper()
	ctx := context.Background()
	s := &partStore{MemoryStore: NewMemoryStore()}
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{side, side}, ChunkShape: []uint64{side, side}, DataType: "int32", Codecs: codecs}, &CreateOptions{Options: Options{Concurrency: 1}})
	must(t, err)
	vals := make([]int64, side*side)
	for i := range vals {
		vals[i] = int64(i)
	}
	must(t, a.Set(ctx, valuesND(a.DataType(), a.Shape(), vals)))
	s.calls, s.bytes = 0, 0
	return a, s
}

// readRegion reads a region of a rawArray, checks its values, and returns how
// many calls and bytes that took.
func readRegion(t *testing.T, a *Array, s *partStore, start, count []uint64) (calls, size int) {
	t.Helper()
	s.calls, s.bytes = 0, 0
	got, err := a.Read(context.Background(), start, count)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range ndValues(t, got) {
		y, x := start[0]+uint64(i)/count[1], start[1]+uint64(i)%count[1]
		if v != int64(y*a.Shape()[1]+x) {
			t.Fatalf("element (%d, %d) is %d", y, x, v)
		}
	}
	return s.calls, s.bytes
}

// A read of an uncompressed chunk takes one request for the bytes from the
// first element it needs to the last one.
func TestUncompressedChunkParts(t *testing.T) {
	const side, row = 1024, 4 * 1024 // a chunk of 4 MiB
	for _, endian := range []string{"little", "big"} {
		a, s := rawArray(t, side, Bytes(endian))
		for _, c := range []struct {
			name         string
			start, count []uint64
			want         int
		}{
			{"one element", []uint64{500, 7}, []uint64{1, 1}, 4},
			{"one row", []uint64{1023, 0}, []uint64{1, side}, row},
			{"a window", []uint64{100, 200}, []uint64{64, 32}, 63*row + 4*32},
			{"one column", []uint64{0, 1000}, []uint64{side, 1}, 1023*row + 4},
			{"everything", []uint64{0, 0}, []uint64{side, side}, side * row},
		} {
			if calls, size := readRegion(t, a, s, c.start, c.count); calls != 1 || size != c.want {
				t.Errorf("%s endian, %s: %d calls and %d bytes, want 1 and %d", endian, c.name, calls, size, c.want)
			}
		}
	}
	// What a store tells about whole chunks counts for smaller ones.
	a, s := rawArray(t, 64, BytesLE())
	for i, want := range []int{4 * 64 * 64, 4, 4} {
		if calls, size := readRegion(t, a, s, []uint64{0, uint64(i)}, []uint64{1, 1}); calls != 1 || size != want {
			t.Errorf("read %d of a small chunk: %d calls and %d bytes, want 1 and %d", i, calls, size, want)
		}
	}
	// Other codecs need all of the chunk.
	for _, codecs := range [][]CodecSpec{{BytesLE(), Crc32c()}, {BytesLE(), Zstd(0)}, {Transpose([]int{1, 0}), BytesLE()}, {Codec("numcodecs.delta", map[string]any{"dtype": "<i4"}), BytesLE()}} {
		a, s := rawArray(t, side, codecs...)
		stored, _, _ := s.MemoryStore.Get(context.Background(), "a/c/0/0", ByteRange{})
		for range 2 {
			if calls, size := readRegion(t, a, s, []uint64{0, 0}, []uint64{1, 1}); calls != 1 || size != len(stored) {
				t.Errorf("%v: %d calls and %d bytes, want 1 and %d", a.Metadata().Codecs, calls, size, len(stored))
			}
		}
	}
}

// Without the size of a chunk, a part of it could not show that the chunk has
// the wrong size. Such stores are asked for a part once, and for whole chunks
// from then on.
func TestChunkPartsInVain(t *testing.T) {
	const side = 1024
	for name, get := range map[string]func(s *partStore, r ByteRange, whole []byte) ([]byte, bool, error){
		"no size": func(_ *partStore, r ByteRange, whole []byte) ([]byte, bool, error) {
			b, err := r.Slice(whole)
			return b, true, err
		},
		"range ignored": func(_ *partStore, _ ByteRange, whole []byte) ([]byte, bool, error) { return whole, true, nil },
		"no ranges": func(_ *partStore, r ByteRange, whole []byte) ([]byte, bool, error) {
			if !r.IsFull() {
				return nil, true, fmt.Errorf("parts of chunks: %w", errors.ErrUnsupported)
			}
			return whole, true, nil
		},
	} {
		a, s := rawArray(t, side, BytesLE())
		whole, _, _ := s.MemoryStore.Get(context.Background(), "a/c/0/0", ByteRange{})
		s.get = func(_ context.Context, _ string, r ByteRange) ([]byte, bool, error) { return get(s, r, whole) }
		for i, want := range []int{2, 1, 1} {
			if calls, _ := readRegion(t, a, s, []uint64{7, 0}, []uint64{1, 3}); calls != want {
				t.Errorf("%s: read %d took %d calls, want %d", name, i, calls, want)
			}
		}
		// Most of the chunk is not read twice to find that out.
		a, _ = OpenArray(context.Background(), &partStore{MemoryStore: s.MemoryStore}, "a", nil)
		b := &partStore{MemoryStore: s.MemoryStore, get: s.get}
		a.src = StoreChunks(b, "a", a.meta.ChunkKeyEncoding)
		if calls, _ := readRegion(t, a, b, []uint64{0, 0}, []uint64{side - 1, side}); calls != 1 {
			t.Errorf("%s: a read of nearly the whole chunk took %d calls", name, calls)
		}
	}
	// Any other error is one of the store.
	a, s := rawArray(t, side, BytesLE())
	s.get = func(context.Context, string, ByteRange) ([]byte, bool, error) { return nil, false, errInjected }
	if _, err := a.Get(context.Background(), Index(0), Index(0)); !errors.Is(err, errInjected) || s.calls != 1 {
		t.Errorf("a failing store: %v after %d calls", err, s.calls)
	}
}

// A chunk of the wrong size is an error, however little of it is needed.
func TestChunkOfWrongSize(t *testing.T) {
	ctx := context.Background()
	for _, side := range []uint64{64, 1024} {
		a, s := rawArray(t, side, BytesLE())
		good, _, _ := s.MemoryStore.Get(ctx, "a/c/0/0", ByteRange{})
		for _, first := range []bool{true, false} { // the first read of the array, or a later one
			for _, size := range []int{0, 2, len(good) - 4, len(good) + 1, 2 * len(good)} {
				if first {
					var err error
					a, err = OpenArray(ctx, s, "a", nil)
					must(t, err)
				}
				must(t, s.Set(ctx, "a/c/0/0", append(slices.Clone(good), good...)[:size]))
				want := fmt.Sprintf("zarr: decoding chunk [0 0]: zarr: decoded chunk has %d bytes, expected %d", size, len(good))
				_, err := a.Get(ctx, Index(0), Index(0))
				_, err2 := a.GetCoordinates(ctx, []int64{0, 1}, []int64{1, 2})
				if fmt.Sprint(err) != want || fmt.Sprint(err2) != want {
					t.Errorf("a chunk of %d bytes: %v and %v, want %s", size, err, err2, want)
				}
				must(t, s.Set(ctx, "a/c/0/0", good))
				readRegion(t, a, s, []uint64{3, 3}, []uint64{1, 1})
			}
		}
	}
}

// A zip archive has a checksum for each chunk, which only a read of the whole
// chunk checks.
func TestDamagedChunkInZip(t *testing.T) {
	ctx := context.Background()
	name := filepath.Join(t.TempDir(), "a.zip")
	s, err := CreateZipStore(name)
	must(t, err)
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{1 << 20}, DataType: "int32", Compressors: []CodecSpec{}}, nil)
	must(t, err)
	must(t, a.Set(ctx, valuesND(a.DataType(), []uint64{}, []int64{0x01020304})))
	must(t, s.Close())
	b, err := os.ReadFile(name)
	must(t, err)
	at := bytes.Index(b, bytes.Repeat([]byte{4, 3, 2, 1}, 10))
	b[at+1<<21]++ // in the middle of the chunk
	must(t, os.WriteFile(name, b, 0o644))
	r, err := OpenZipStore(name)
	must(t, err)
	defer r.Close()
	if a, err = OpenArray(ctx, r, "a", nil); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if got, err := a.Get(ctx, Index(5)); !errors.Is(err, zip.ErrChecksum) {
			t.Errorf("read %v, %v from a chunk with a wrong checksum", got, err)
		}
	}
}

// Selections of every kind read the same from uncompressed chunks as from
// compressed ones.
func TestChunkPartValues(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(1))
	shape := []uint64{23, 31, 7}
	var arrays []*Array
	vals := make([]int64, numElements(shape))
	for i := range vals {
		vals[i] = rng.Int63n(1000)
	}
	for _, codecs := range [][]CodecSpec{{BytesLE()}, {Bytes("big")}, {BytesLE(), Zstd(0)}} {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: shape, ChunkShape: []uint64{10, 16, 5}, DataType: "int16", Codecs: codecs}, nil)
		must(t, err)
		must(t, a.Set(ctx, valuesND(a.DataType(), shape, vals)))
		arrays = append(arrays, a)
	}
	for i := range 2000 {
		sel, lists := make([]DimSelector, len(shape)), make([][]int64, len(shape))
		n := 1 + rng.Intn(4)
		for d, size := range shape {
			lo := rng.Int63n(int64(size))
			hi := lo + 1 + rng.Int63n(int64(size)-lo)
			sel[d] = []DimSelector{Index(lo), Slice(lo, hi), SliceStep(lo, hi, 1+rng.Int63n(4)), Indices(hi-1, lo, lo)}[rng.Intn(4)]
			for range n {
				lists[d] = append(lists[d], rng.Int63n(int64(size)))
			}
		}
		var got [3][]string
		for k, a := range arrays {
			x, err := a.Get(ctx, sel...)
			must(t, err)
			y, err := a.GetCoordinates(ctx, lists...)
			must(t, err)
			got[k] = []string{fmt.Sprint(x.Shape, x.Data), fmt.Sprint(y.Shape, y.Data)}
		}
		if !slices.Equal(got[0], got[2]) || !slices.Equal(got[1], got[2]) {
			t.Fatalf("selection %d, %v and points %v: %s", i, sel, lists, strings.Join(slices.Concat(got[:]...), "\n"))
		}
	}
}

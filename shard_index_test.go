package zarr

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"hash/crc32"
	"math/rand"
	"slices"
	"strings"
	"sync"
	"testing"
)

// hashStore reports the size of each value and its hash as the version, unless
// it is silent, and counts what is read.
type hashStore struct {
	*MemoryStore
	silent bool
	mu     sync.Mutex
	calls  int
	bytes  int
	onGet  func(calls int) // called with the number of calls so far
}

func (s *hashStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	v, ok, err := s.MemoryStore.Get(ctx, key, ByteRange{})
	if ok && !s.silent {
		ReportValue(ctx, ValueInfo{Size: int64(len(v)), Version: fmt.Sprintf("%x", sha256.Sum256(v))})
	}
	if ok {
		v, err = r.Slice(v)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls++
	s.bytes += len(v)
	if s.onGet != nil {
		s.onGet(s.calls)
	}
	return v, ok, err
}

func (s *hashStore) reset(onGet func(int)) { s.calls, s.bytes, s.onGet = 0, 0, onGet }

// Tiles of one shard take one request each once the shard's index is kept,
// which needs the option, room for the index and a store that reports versions.
func TestShardIndexCacheRequests(t *testing.T) {
	ctx := context.Background()
	const side, tile, tiles = 512, 16, 100
	const index = 16*(side/tile)*(side/tile) + 4
	whole := []uint64{side, side}
	pixels := make([]uint8, side*side)
	for i := range pixels {
		pixels[i] = uint8(i%251) ^ uint8(i>>9)
	}
	for _, c := range []struct {
		name    string
		cache   int
		silent  bool
		indexes int
	}{
		{"kept", 1 << 20, false, 1},
		{"off", 0, false, tiles},
		{"too small", index, false, tiles}, // the version takes room, too
		{"no versions", 1 << 20, true, tiles},
	} {
		s := &hashStore{MemoryStore: NewMemoryStore(), silent: c.silent}
		a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: whole, ChunkShape: []uint64{tile, tile}, ShardShape: whole, DataType: "uint8", Compressors: []CodecSpec{}},
			&CreateOptions{Options: Options{ShardIndexCacheBytes: c.cache}})
		must(t, err)
		must(t, WriteFrom(ctx, a, []uint64{0, 0}, whole, pixels))
		s.reset(nil)
		dst := make([]uint8, tile*tile)
		for i := range uint64(tiles) {
			y, x := i*37%(side/tile)*tile, i*11%(side/tile)*tile
			must(t, ReadInto(ctx, a, []uint64{y, x}, []uint64{tile, tile}, dst))
			for j, v := range dst {
				if want := pixels[(y+uint64(j/tile))*side+x+uint64(j%tile)]; v != want {
					t.Fatalf("%s: tile %d holds %d, want %d", c.name, i, v, want)
				}
			}
		}
		if s.calls != tiles+c.indexes || s.bytes != tiles*tile*tile+c.indexes*index {
			t.Errorf("%s: %d tiles took %d requests and %d bytes, want the index %d times", c.name, tiles, s.calls, s.bytes, c.indexes)
		}
	}
}

// Whoever changes a shard, an array that keeps its index reads what one that
// keeps none reads.
func TestShardIndexCacheSeesWrites(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(1))
	shape := []uint64{24, 32}
	for _, codecs := range [][]CodecSpec{{}, {Zstd(0)}} {
		for _, codecs := range [][]CodecSpec{
			{Sharding([]uint64{2, 4}, append([]CodecSpec{BytesLE()}, codecs...), nil, "end")},
			{Sharding([]uint64{6, 8}, []CodecSpec{Sharding([]uint64{2, 4}, append([]CodecSpec{BytesLE()}, codecs...), nil, "start")}, nil, "start")},
		} {
			s := &hashStore{MemoryStore: NewMemoryStore()}
			keeps, err := CreateArray(ctx, s, "a", ArraySpec{Shape: shape, ChunkShape: []uint64{12, 16}, DataType: "int16", FillValue: 7, Codecs: codecs},
				&CreateOptions{Options: Options{ShardIndexCacheBytes: 2000}}) // two or three of the four indexes
			must(t, err)
			other, err := OpenArray(ctx, s, "a", nil)
			must(t, err)
			hits := 0
			for range 1500 {
				start, count := make([]uint64, 2), make([]uint64, 2)
				for d, n := range shape {
					start[d] = uint64(rng.Intn(int(n)))
					count[d] = 1 + uint64(rng.Intn(int(min(n-start[d], 10))))
				}
				switch op := rng.Intn(10); {
				case op < 2:
					vals := make([]int64, count[0]*count[1])
					for i := range vals {
						vals[i] = int64(rng.Intn(3) * 7) // the fill value removes inner chunks
					}
					w := []*Array{keeps, other}[op]
					must(t, w.Write(ctx, start, valuesND(w.DataType(), count, vals)))
				case op == 2 && rng.Intn(5) == 0:
					must(t, s.Delete(ctx, fmt.Sprintf("a/c/%d/%d", start[0]/12, start[1]/16)))
				default:
					want, err := other.Read(ctx, start, count)
					must(t, err)
					before := s.calls
					got, err := keeps.Read(ctx, start, count)
					must(t, err)
					if !bytes.Equal(got.Data, want.Data) {
						t.Fatalf("read %v at %v, want %v", got.Data, start, want.Data)
					}
					if s.calls == before+1 {
						hits++
					}
				}
			}
			if hits < 100 {
				t.Errorf("only %d reads took one request", hits)
			}
		}
	}
}

// A shard that is replaced or deleted between the requests of a read that uses
// a kept index: the read starts over, and nothing of the old shard is left.
func TestShardReplacedDuringRead(t *testing.T) {
	for _, fill := range []string{"none", ""} {
		t.Run(fmt.Sprintf("fill value %q", fill), func(t *testing.T) { shardReplacedDuringRead(t, fill) })
	}
}

func shardReplacedDuringRead(t *testing.T, fill string) {
	ctx := context.Background()
	s := &hashStore{MemoryStore: NewMemoryStore()}
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{7}, ChunkShape: []uint64{1}, ShardShape: []uint64{7}, DataType: "string", FillValue: fill, Compressors: []CodecSpec{}},
		&CreateOptions{Options: Options{ShardIndexCacheBytes: 1 << 20, Concurrency: 1}})
	must(t, err)
	// The even strings take one request each: those between them are too long
	// to be read along.
	shard := func(words ...string) []byte {
		all := make([]string, 7)
		for i := range all {
			if all[i] = strings.Repeat("x", 1<<20+1); i%2 == 0 {
				all[i] = words[i/2]
			}
		}
		n, err := FromStrings([]uint64{7}, all)
		must(t, err)
		must(t, a.Set(ctx, n))
		b, _, err := s.MemoryStore.Get(ctx, "a/c/0", ByteRange{})
		must(t, err)
		return b
	}
	old, replaced := []string{"a", "b", "c", "d"}, []string{fill, "longer", fill, "words"}
	next, first := shard(replaced...), shard(old...)
	for _, c := range []struct {
		what   string
		change func() error
		want   []string
	}{
		{"replaced", func() error { return s.Set(ctx, "a/c/0", next) }, replaced},
		{"deleted", func() error { return s.Delete(ctx, "a/c/0") }, []string{fill, fill, fill, fill}},
	} {
		for at := 1; at <= 4; at++ {
			must(t, s.Set(ctx, "a/c/0", first))
			for round, want := range [][]string{old, c.want} {
				if at == 4 {
					want = old // changed after the last request
				}
				s.reset(func(calls int) {
					if round == 1 && calls == at {
						must(t, c.change())
					}
				})
				got, err := a.Get(ctx, Indices(0, 2, 4, 6))
				must(t, err)
				if !slices.Equal(got.Strings, want) {
					t.Errorf("%s after request %d: read %v, want %v", c.what, at, got.Strings, want)
				}
			}
		}
	}
}

// The kept index of a damaged shard is no reason to fail once the shard has
// been replaced, even if it shows without a request that something is wrong.
func TestKeptIndexOfDamagedShard(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		name   string
		inner  []CodecSpec
		off, n uint64 // the damaged entry
	}{
		{"offset too large", []CodecSpec{BytesLE()}, 1 << 63, 4},
		{"outside the shard", []CodecSpec{BytesLE()}, 1000, 4},
		{"nested shard too short", []CodecSpec{Sharding([]uint64{2}, []CodecSpec{BytesLE()}, nil, "end")}, 0, 3},
	} {
		s := &hashStore{MemoryStore: NewMemoryStore()}
		a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{12}, ChunkShape: []uint64{12}, DataType: "uint8", Codecs: []CodecSpec{Sharding([]uint64{4}, c.inner, nil, "end")}},
			&CreateOptions{Options: Options{ShardIndexCacheBytes: 1 << 20}})
		must(t, err)
		vals := []uint8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		must(t, WriteFrom(ctx, a, []uint64{0}, []uint64{12}, vals))
		good, _, err := s.Get(ctx, "a/c/0", ByteRange{})
		must(t, err)
		bad := slices.Clone(good)
		index := bad[len(bad)-3*16-4:]
		putUint(index[16:24], c.off) // of the second inner chunk
		putUint(index[24:32], c.n)
		putUint(index[48:], uint64(crc32.Checksum(index[:48], castagnoli)))
		must(t, s.Set(ctx, "a/c/0", bad))
		first, err := ReadSlice[uint8](ctx, a, []uint64{0}, []uint64{4}) // keeps the index
		if err != nil || !slices.Equal(first, vals[:4]) {
			t.Fatalf("%s: read %v, %v", c.name, first, err)
		}
		must(t, s.Set(ctx, "a/c/0", good))
		got, err := ReadSlice[uint8](ctx, a, []uint64{4}, []uint64{2})
		if err != nil || !slices.Equal(got, vals[4:6]) {
			t.Errorf("%s: read %v, %v after the shard was replaced", c.name, got, err)
		}
	}
}

// The cache keeps within its limit and drops the index not used for longest.
func TestShardIndexCacheLimit(t *testing.T) {
	ix := make(shardIndex, 200)
	one := (&indexItem{shard: "[0]", version: "v", index: ix}).size()
	c := &indexCache{limit: 3 * one}
	for i := range uint64(4) {
		c.of([]uint64{i}).put(ix, "v")
		c.of([]uint64{0}).get()
	}
	for i, want := range []bool{true, false, true, true} {
		if got, _ := c.of([]uint64{uint64(i)}).get(); (got != nil) != want {
			t.Errorf("index %d kept: %v, want %v", i, got != nil, want)
		}
	}
	c.of([]uint64{0}).put(ix, "w") // replaces it
	c.of([]uint64{9}).put(make(shardIndex, 2000), "v")
	if _, v := c.of([]uint64{0}).get(); v != "w" || len(c.items) != 3 || c.order.Len() != 3 || c.size != 3*one {
		t.Errorf("version %q, %d and %d indexes, %d bytes", v, len(c.items), c.order.Len(), c.size)
	}
	c.of([]uint64{0}).put(ix, "") // of no known version
	if got, _ := c.of([]uint64{0}).get(); got != nil || c.size != 2*one {
		t.Errorf("kept an index without a version, %d bytes", c.size)
	}
}

// Reads and writes at the same time, for the race detector.
func TestShardIndexCacheConcurrentUse(t *testing.T) {
	ctx := context.Background()
	s := &hashStore{MemoryStore: NewMemoryStore()}
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{64}, ChunkShape: []uint64{2}, ShardShape: []uint64{16}, DataType: "int32"},
		&CreateOptions{Options: Options{ShardIndexCacheBytes: 1500}})
	must(t, err)
	var wg sync.WaitGroup
	for w := range int64(4) {
		wg.Go(func() {
			for i := range int64(50) {
				if err := a.Set(ctx, valuesND(a.DataType(), []uint64{}, []int64{i}), Slice(16*w+1, 16*w+7)); err != nil {
					t.Error(err)
				}
				a.Get(ctx, SliceStep(0, End, 5)) // of shards that are being written
				if got, err := a.Get(ctx, Slice(16*w, 16*w+4)); err != nil || !bytes.Equal(got.Data[4:], valuesND(a.DataType(), []uint64{3}, []int64{i, i, i}).Data) {
					t.Errorf("read %v, %v after writing %d", got, err, i)
				}
			}
		})
	}
	wg.Wait()
}

// What a store reports reaches the array through stores around it, which can
// add to it. Of a call that reads two versions, none is known.
func TestReportValue(t *testing.T) {
	v := func(s string) ValueInfo { return ValueInfo{Version: s} }
	n := func(n int64) ValueInfo { return ValueInfo{Size: n} }
	ReportValue(context.Background(), v("a")) // to no one
	for _, c := range []struct {
		reports []ValueInfo
		want    ValueInfo
	}{
		{nil, ValueInfo{}},
		{[]ValueInfo{v("a")}, v("a")},
		{[]ValueInfo{v("a"), v(""), v("a")}, v("a")},
		{[]ValueInfo{v("a"), v("b"), v("b")}, ValueInfo{}},
		{[]ValueInfo{n(5), v("a")}, ValueInfo{Version: "a", Size: 5}},
		{[]ValueInfo{n(5), {Version: "a", Size: 6}, n(6)}, v("a")},
	} {
		ctx, info := expectReport(context.Background())
		ctx, cancel := context.WithCancel(ctx)
		for _, r := range c.reports {
			ReportValue(ctx, r)
		}
		cancel()
		if got := info(); got != c.want {
			t.Errorf("%v: %v, want %v", c.reports, got, c.want)
		}
	}
}

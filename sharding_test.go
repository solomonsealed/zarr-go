package zarr

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// chunkKeys lists the store's keys other than metadata documents.
func chunkKeys(t *testing.T, s *MemoryStore) []string {
	t.Helper()
	var out []string
	for _, k := range storeKeys(t, s) {
		if !strings.HasSuffix(k, "zarr.json") {
			out = append(out, k)
		}
	}
	return out
}

// Sharding among other codecs (an array-to-array codec before it, a
// bytes-to-bytes codec after it, or a nested sharding codec followed by
// one): Options.WriteEmptyChunks reaches every sharding codec, so shards
// written with it keep their inner chunks of fill values and read back,
// and without it a shard of fill values is deleted.
func TestShardingAmongCodecs(t *testing.T) {
	ctx := context.Background()
	bytesOnly := []CodecSpec{Bytes("")}
	layouts := []struct {
		name  string
		shape []uint64
		codec []CodecSpec
		size  int // stored size of a shard written with WriteEmptyChunks, if checked
	}{
		// zarr-python 3.4.2 writes 44 bytes: 2 inner chunks of 2 bytes,
		// a 32-byte index and its checksum, and the outer checksum.
		{name: "outer checksum", shape: []uint64{4}, size: 44,
			codec: []CodecSpec{Sharding([]uint64{2}, bytesOnly, nil, "end"), Crc32c()}},
		{name: "transpose before", shape: []uint64{2, 4},
			codec: []CodecSpec{Transpose([]int{1, 0}), Sharding([]uint64{2, 1}, bytesOnly, nil, "end")}},
		{name: "nested then checksum", shape: []uint64{4},
			codec: []CodecSpec{Sharding([]uint64{2}, []CodecSpec{Sharding([]uint64{1}, bytesOnly, nil, "end"), Crc32c()}, nil, "start")}},
	}
	for _, l := range layouts {
		for _, writeEmpty := range []bool{true, false} {
			name := l.name
			if writeEmpty {
				name += "/write empty"
			}
			t.Run(name, func(t *testing.T) {
				s := NewMemoryStore()
				opts := &CreateOptions{Options: Options{WriteEmptyChunks: writeEmpty}}
				a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: l.shape, ChunkShape: l.shape, DataType: "uint8", Codecs: l.codec}, opts)
				if err != nil {
					t.Fatal(err)
				}
				n := numElements(l.shape)
				check := func(when string, want []uint8) {
					t.Helper()
					for _, h := range []string{"same handle", "reopened"} {
						b := a
						if h == "reopened" {
							if b, err = OpenArray(ctx, s, "a", &opts.Options); err != nil {
								t.Fatal(err)
							}
						}
						got, err := b.ReadAll(ctx)
						if err != nil {
							t.Fatalf("%s, %s: %v", when, h, err)
						}
						if !slices.Equal(got.Data, want) {
							t.Errorf("%s, %s: read %v, want %v", when, h, got.Data, want)
						}
						last := make([]DimSelector, len(l.shape))
						for d := range last {
							last[d] = Index(int64(l.shape[d] - 1))
						}
						if v, err := b.Get(ctx, last...); err != nil || v.Data[0] != want[n-1] {
							t.Errorf("%s, %s: last element %v, error %v", when, h, v, err)
						}
					}
				}

				zeros, _ := FromSlice(l.shape, make([]uint8, n))
				if err := a.Set(ctx, zeros); err != nil {
					t.Fatal(err)
				}
				keys := chunkKeys(t, s)
				switch {
				case !writeEmpty && len(keys) != 0:
					t.Errorf("fill values stored as %v", keys)
				case writeEmpty && len(keys) != 1:
					t.Errorf("chunks %v, want one shard", keys)
				case writeEmpty && l.size > 0:
					if b, _, _ := s.Get(ctx, keys[0], ByteRange{}); len(b) != l.size {
						t.Errorf("shard of %d bytes, want %d", len(b), l.size)
					}
				}
				check("fill values", make([]uint8, n))

				vals := make([]uint8, n)
				vals[n-1] = 5
				data, _ := FromSlice(l.shape, vals)
				if err := a.Set(ctx, data); err != nil {
					t.Fatal(err)
				}
				check("one value", vals)
				if err := a.Set(ctx, zeros); err != nil {
					t.Fatal(err)
				}
				check("fill values again", make([]uint8, n))
				if keys := chunkKeys(t, s); !writeEmpty && len(keys) != 0 {
					t.Errorf("fill values stored as %v", keys)
				}
			})
		}
	}
}

// Codecs before sharding can turn values into the fill value: the shard
// then has no inner chunks, and is deleted (as zarr-python deletes it)
// rather than stored empty or as a lone checksum.
func TestShardEmptiedByFilter(t *testing.T) {
	ctx := context.Background()
	round := Codec("numcodecs.fixedscaleoffset", map[string]any{"offset": 0, "scale": 1, "dtype": "<f8", "astype": "<i4"})
	shard := Sharding([]uint64{2}, []CodecSpec{Bytes("")}, nil, "end")
	for name, codecs := range map[string][]CodecSpec{
		"checksum after": {round, shard, Crc32c()},
		"sharding last":  {round, shard},
	} {
		t.Run(name, func(t *testing.T) {
			s := NewMemoryStore()
			a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{4}, DataType: "float64", Codecs: codecs}, nil)
			if err != nil {
				t.Fatal(err)
			}
			small, _ := FromSlice([]uint64{4}, []float64{0.1, 0.2, 0.3, 0.4})
			if err := a.Set(ctx, small); err != nil {
				t.Fatal(err)
			}
			if keys := chunkKeys(t, s); len(keys) != 0 {
				t.Errorf("stored %v", keys)
			}
			got, err := a.ReadAll(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if vals, _ := got.Float64s(); !slices.Equal(vals, []float64{0, 0, 0, 0}) {
				t.Errorf("read %v", vals)
			}
		})
	}
}

// A filter with an integer dtype on float data before the sharding codec
// (#94) writes the shards zarr-python 3.4.1 writes. The fill value at the
// sharding codec is the array's converted by value, as zarr-python has it:
// 1 for 1.0, so the inner chunk left out is the one that holds the bit
// pattern 1, and reading fills it in with that. (zarr-python itself reads
// such an array as the values of its bit patterns.)
func TestShardAfterFilterDType(t *testing.T) {
	ctx := context.Background()
	codecs := []CodecSpec{
		Codec("numcodecs.astype", map[string]any{"encode_dtype": "<i8", "decode_dtype": "<i4"}),
		Sharding([]uint64{2}, []CodecSpec{Bytes("")}, nil, "end"),
	}
	for _, c := range []struct{ name, data, shard string }{
		{"bit pattern of the fill value", "01000000010000000000204000006040",
			"00002040000000000000604000000000ffffffffffffffffffffffffffffffff000000000000000010000000000000000d74814b"},
		{"fill values", "0000803f0000803f0000204000006040",
			"0000803f000000000000803f00000000000020400000000000006040000000000000000000000000100000000000000010000000000000001000000000000000da136a9d"},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := NewMemoryStore()
			a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{4}, DataType: "float32", FillValue: float32(1), Codecs: codecs}, nil)
			if err != nil {
				t.Fatal(err)
			}
			raw, _ := hex.DecodeString(c.data)
			if err := a.Set(ctx, &NDArray{Shape: []uint64{4}, DataType: a.DataType(), Data: raw}); err != nil {
				t.Fatal(err)
			}
			keys := chunkKeys(t, s)
			if len(keys) != 1 {
				t.Fatalf("stored %v", keys)
			}
			if b, _, _ := s.Get(ctx, keys[0], ByteRange{}); hex.EncodeToString(b) != c.shard {
				t.Errorf("shard %x, want %s", b, c.shard)
			}
			got, err := a.ReadAll(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if hex.EncodeToString(got.Data) != c.data {
				t.Errorf("read %x, want %s", got.Data, c.data)
			}
		})
	}
}

// peakStore counts the Get calls in progress, each of which waits a while
// so that calls made in parallel overlap.
type peakStore struct {
	*MemoryStore
	mu           sync.Mutex
	active, peak int
	calls        int
	onGet        func(calls int) // called with the number of calls so far
}

func (s *peakStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	s.mu.Lock()
	s.active++
	s.calls++
	s.peak = max(s.peak, s.active)
	if s.onGet != nil {
		s.onGet(s.calls)
	}
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.active--
		s.mu.Unlock()
	}()
	select {
	case <-time.After(5 * time.Millisecond):
	case <-ctx.Done():
	}
	return s.MemoryStore.Get(ctx, key, r)
}

func (s *peakStore) reset(onGet func(int)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.peak, s.calls, s.onGet = 0, 0, onGet
}

// One read has at most Options.Concurrency store calls in progress at
// once, however many shards, inner chunks and nested shards it reads
// (#32). Before, each shard read its inner chunks with a pool of its own,
// as large as the limit, so a read could make Concurrency² calls at once.
func TestShardedReadConcurrency(t *testing.T) {
	ctx := context.Background()
	// Inner chunks more than 1 MiB apart are read with separate requests.
	big := strings.Repeat("x", 1<<20+1)
	words := make([]string, 14)
	for i := range words {
		words[i] = fmt.Sprint(i)
		if i%7%2 == 1 {
			words[i] = big
		}
	}
	strs, err := FromStrings([]uint64{14}, words)
	must(t, err)
	nums := make([]uint8, 64)
	for i := range nums {
		nums[i] = uint8(i)
	}
	ints, err := FromSlice([]uint64{64}, nums)
	must(t, err)
	var even, mostly []int64
	for i := int64(0); i < 64; i++ {
		if i < 14 && i%7%2 == 0 {
			even = append(even, i)
		}
		if i%16 < 14 {
			mostly = append(mostly, i)
		}
	}
	for _, c := range []struct {
		name string
		spec ArraySpec
		data *NDArray
		sel  DimSelector
	}{
		// 2 shards of 7 strings: 4 short ones, read separately, in each.
		{"inner chunks", ArraySpec{Shape: []uint64{14}, ChunkShape: []uint64{1}, ShardShape: []uint64{7}, DataType: "string", Compressors: []CodecSpec{}}, strs, Indices(even...)},
		// 4 shards of 8 nested shards of 2: 7 nested shards read in each.
		{"nested shards", ArraySpec{Shape: []uint64{64}, ChunkShape: []uint64{16}, DataType: "uint8", Codecs: []CodecSpec{
			Sharding([]uint64{2}, []CodecSpec{Sharding([]uint64{1}, []CodecSpec{BytesLE()}, nil, "end")}, nil, "end"),
		}}, ints, Indices(mostly...)},
	} {
		for _, limit := range []int{1, 2, 4} {
			t.Run(fmt.Sprintf("%s/%d", c.name, limit), func(t *testing.T) {
				s := &peakStore{MemoryStore: NewMemoryStore()}
				a, err := CreateArray(ctx, s, "a", c.spec, &CreateOptions{Options: Options{Concurrency: limit}})
				must(t, err)
				must(t, a.Set(ctx, c.data))
				want, err := a.Get(ctx, c.sel)
				must(t, err)
				s.reset(nil)
				got, err := a.Get(ctx, c.sel)
				must(t, err)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("read %v, want %v", got, want)
				}
				t.Logf("%d store calls, at most %d at once", s.calls, s.peak)
				if s.peak > limit {
					t.Errorf("%d store calls at once with Concurrency %d", s.peak, limit)
				}

				// Canceled once reading has begun, the read stops and
				// leaves no store call in progress.
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				s.reset(func(calls int) {
					if calls == 2 {
						cancel()
					}
				})
				if _, err := a.Get(ctx, c.sel); !errors.Is(err, context.Canceled) {
					t.Errorf("canceled read: %v", err)
				}
				s.mu.Lock()
				defer s.mu.Unlock()
				if s.active != 0 || s.peak > limit {
					t.Errorf("canceled read: %d store calls in progress after it returned, %d at once", s.active, s.peak)
				}
			})
		}
	}
}

// slowCodec is a bytes-to-bytes codec that takes a millisecond for each
// chunk. It fails, or panics, for chunks whose first byte is in bad or worse.
type slowCodec struct{ bad, worse []byte }

func (c slowCodec) Decode(in []byte) ([]byte, error) {
	if len(in) == 0 {
		return in, nil // CreateArray tries the codec
	}
	time.Sleep(time.Millisecond)
	if slices.Contains(c.worse, in[0]) {
		panic(fmt.Sprintf("chunk %d", in[0]))
	}
	if i := slices.Index(c.bad, in[0]); i >= 0 {
		// The first ones fail last.
		time.Sleep(time.Duration(len(c.bad)-i) * time.Millisecond)
		return nil, fmt.Errorf("chunk %d is bad", in[0])
	}
	return in, nil
}

func (c slowCodec) Encode(in []byte) ([]byte, error) { return c.Decode(in) }

// The inner chunks of a shard are coded at the same time, and one read or
// write codes at most Options.Concurrency of them at once, however many shards
// they are in. The clock of the synctest bubble moves only when every
// goroutine waits, so the time taken tells how many were coded at once.
func TestInnerChunksAtOnce(t *testing.T) {
	RegisterBytesCodec("test.slow", func(json.RawMessage, int) (BytesCodec, error) { return slowCodec{}, nil })
	const side, inner, chunks = 32, 4, 64
	whole := []uint64{side, side}
	leaf := []CodecSpec{BytesLE(), {Name: "test.slow"}}
	for _, c := range []struct {
		name string
		spec ArraySpec
	}{
		{"one shard", ArraySpec{ShardShape: whole}},
		{"4 shards", ArraySpec{ShardShape: []uint64{side / 2, side / 2}}},
		{"nested shards", ArraySpec{ChunkShape: []uint64{side, side / 2}, Codecs: []CodecSpec{
			Sharding([]uint64{side / 4, side / 4}, []CodecSpec{Sharding([]uint64{inner, inner}, leaf, nil, "end")}, nil, "end"),
		}}},
		{"among codecs", ArraySpec{ChunkShape: whole, Codecs: []CodecSpec{Transpose([]int{1, 0}), Sharding([]uint64{inner, inner}, leaf, nil, "end"), Crc32c()}}},
	} {
		c.spec.Shape, c.spec.DataType = whole, "uint8"
		if c.spec.Codecs == nil {
			c.spec.ChunkShape, c.spec.Compressors = []uint64{inner, inner}, leaf[1:]
		}
		for _, limit := range []int{1, 2, 8} {
			t.Run(fmt.Sprintf("%s/%d", c.name, limit), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					ctx := t.Context()
					a, err := CreateArray(ctx, NewMemoryStore(), "a", c.spec, &CreateOptions{Options: Options{Concurrency: limit}})
					must(t, err)
					vals := make([]uint8, side*side)
					for i := range vals {
						vals[i] = uint8(i%251 + 1)
					}
					check := func(what string, coded int, f func() error) {
						t.Helper()
						start := time.Now()
						must(t, f())
						// More than limit at once would take less time. Between
						// shards, a place can stay empty for the time of a chunk.
						took, least := time.Since(start), time.Duration(coded/limit)*time.Millisecond
						if took < least || took > least*3/2 {
							t.Errorf("%s: %d inner chunks took %v, want %v with Concurrency %d", what, coded, took, least, limit)
						}
					}
					check("write", chunks, func() error { return WriteFrom(ctx, a, []uint64{0, 0}, whole, vals) })
					got := make([]uint8, len(vals))
					check("read", chunks, func() error { return ReadInto(ctx, a, []uint64{0, 0}, whole, got) })
					if !bytes.Equal(got, vals) {
						t.Error("read other values")
					}
					if c.name == "one shard" {
						check("ReadChunk", chunks, func() error { _, err := a.ReadChunk(ctx, []uint64{0, 0}); return err })
						// Every inner chunk is changed in part: decoded and encoded.
						check("partial write", 2*chunks, func() error { return a.Set(ctx, valuesND(a.DataType(), []uint64{}, []int64{7}), SliceStep(0, End, 2)) })
					}
				})
			})
		}
	}
}

// Of several inner chunks that fail, the error is always that of the first
// one, as if they were coded one after another, and a codec's panic is an
// error in whatever goroutine it happens.
func TestInnerChunkErrors(t *testing.T) {
	const n = 32
	vals := make([]uint8, n)
	for i := range vals {
		vals[i] = uint8(i + 1)
	}
	register := func(c slowCodec) {
		RegisterBytesCodec("test.slow", func(json.RawMessage, int) (BytesCodec, error) { return c, nil })
	}
	for _, c := range []struct {
		codec slowCodec
		want  string
	}{
		{slowCodec{bad: []byte{5, 6, 9, 30}}, "chunk 5 is bad"},
		{slowCodec{worse: []byte{6, 7}}, "panic while processing a chunk: chunk 6"},
	} {
		synctest.Test(t, func(t *testing.T) {
			ctx := t.Context()
			s := NewMemoryStore()
			register(slowCodec{})
			a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{n}, ChunkShape: []uint64{1}, ShardShape: []uint64{n}, DataType: "uint8",
				Compressors: []CodecSpec{{Name: "test.slow"}}}, nil)
			must(t, err)
			must(t, WriteFrom(ctx, a, []uint64{0}, []uint64{n}, vals))
			before, _, _ := s.Get(ctx, "a/c/0", ByteRange{})
			register(c.codec)
			a, err = OpenArray(ctx, s, "a", &Options{Concurrency: 8})
			must(t, err)
			for name, f := range map[string]func() error{
				"ReadAll":   func() error { _, err := a.ReadAll(ctx); return err },
				"Read":      func() error { _, err := a.Read(ctx, []uint64{1}, []uint64{n - 1}); return err },
				"ReadChunk": func() error { _, err := a.ReadChunk(ctx, []uint64{0}); return err },
				"WriteFrom": func() error { return WriteFrom(ctx, a, []uint64{0}, []uint64{n}, vals) },
			} {
				if err := f(); err == nil || !strings.HasSuffix(err.Error(), c.want) {
					t.Errorf("%s: got %v, want %q", name, err, c.want)
				}
			}
			if after, _, _ := s.Get(ctx, "a/c/0", ByteRange{}); !bytes.Equal(after, before) {
				t.Error("the failed write changed the shard")
			}
		})
	}
}

// A 0-d array with an empty shard shape is sharded, as zarr-python
// 3.4.2's create_array(shape=(), chunks=(), shards=()) shards it, and a
// shard shape with dimensions is refused (#42).
func TestShardedScalar(t *testing.T) {
	ctx := context.Background()
	// The shards zarr-python writes for the value 7.
	for loc, want := range map[string]string{
		"end":   "070000000000000000000200000000000000a46008d0",
		"start": "14000000000000000200000000000000f0e42a000700",
	} {
		t.Run(loc, func(t *testing.T) {
			s := NewMemoryStore()
			a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{}, ShardShape: []uint64{}, IndexLocation: loc, DataType: "int16", Compressors: []CodecSpec{}}, nil)
			must(t, err)
			if c := a.Metadata().Codecs; len(c) != 1 || c[0].Name != "sharding_indexed" {
				t.Fatalf("codecs %v", c)
			}
			if a.Shards() == nil || len(a.Shards()) != 0 || len(a.Chunks()) != 0 {
				t.Errorf("chunks %v, shards %v; want [] and []", a.Chunks(), a.Shards())
			}
			seven, _ := FromSlice([]uint64{}, []int16{7})
			must(t, a.Set(ctx, seven))
			if got, _, _ := s.Get(ctx, "a/c", ByteRange{}); hex.EncodeToString(got) != want {
				t.Errorf("shard %x, want %s", got, want)
			}
			b, err := OpenArray(ctx, s, "a", nil)
			must(t, err)
			for _, arr := range []*Array{a, b} {
				got, err := ReadSlice[int16](ctx, arr, nil, nil)
				if err != nil || len(got) != 1 || got[0] != 7 {
					t.Errorf("read %v, %v", got, err)
				}
			}
			zero, _ := FromSlice([]uint64{}, []int16{0})
			must(t, a.Set(ctx, zero))
			if keys := chunkKeys(t, s); len(keys) != 0 {
				t.Errorf("a shard of the fill value is stored: %v", keys)
			}
		})
	}
	// zarr-python: "chunks has 1 dimensions but shape has 0 dimensions".
	if _, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{}, ShardShape: []uint64{1}, DataType: "int16"}, nil); err == nil || !strings.Contains(err.Error(), "shard shape [1] does not match shape []") {
		t.Errorf("shard shape [1] for a 0-d array: %v", err)
	}
	// Without a shard shape, a 0-d array is not sharded.
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{}, DataType: "int16"}, nil)
	must(t, err)
	if a.Shards() != nil {
		t.Errorf("shards %v without a shard shape", a.Shards())
	}
}

// A new array's sharding codec must split every chunk of the array's grid
// as stored, before any transpose, as zarr-python 3.4.2 requires to create
// or open it (#40). Stored arrays Go can read are still read.
func TestShardEdgeChecks(t *testing.T) {
	ctx := context.Background()
	shard := func(inner ...uint64) CodecSpec { return Sharding(inner, []CodecSpec{BytesLE()}, nil, "end") }
	transposed := func(inner ...uint64) ArraySpec {
		return ArraySpec{Shape: []uint64{4, 6}, ChunkShape: []uint64{4, 6}, DataType: "int16", Codecs: []CodecSpec{Transpose([]int{1, 0}), shard(inner...)}}
	}
	for _, c := range []struct {
		name string
		spec ArraySpec
		err  string
	}{
		// zarr-python refuses it; Go created it.
		{"transposed 3×2", transposed(3, 2), "chunk edge length 4 in dimension 0 is not divisible by the shard's inner chunk size 3"},
		// zarr-python creates it, and loses the last row of each chunk.
		{"transposed 2×3", transposed(2, 3), "shard shape [6 4] is not a multiple of inner chunk shape [2 3]"},
		{"transposed 2×2", transposed(2, 2), ""},
		// zarr-python refuses it; Go created it, then could not write the
		// second chunk.
		{"rectilinear", ArraySpec{Shape: []uint64{6}, ChunkShape: []uint64{4}, ChunkEdges: [][]uint64{{4, 2}}, DataType: "int16", Codecs: []CodecSpec{shard(4)}},
			"chunk edge length 2 in dimension 0 is not divisible by the shard's inner chunk size 4"},
		{"rectilinear 2", ArraySpec{Shape: []uint64{6}, ChunkShape: []uint64{4}, ChunkEdges: [][]uint64{{4, 2}}, DataType: "int16", Codecs: []CodecSpec{shard(2)}}, ""},
		// Inside a shard, zarr-python checks the shape a codec receives.
		{"nested transposed 3×2", ArraySpec{Shape: []uint64{4, 6}, ChunkShape: []uint64{4, 6}, DataType: "int16",
			Codecs: []CodecSpec{Sharding([]uint64{4, 6}, []CodecSpec{Transpose([]int{1, 0}), shard(3, 2)}, nil, "end")}}, ""},
		{"transposed in shards", ArraySpec{Shape: []uint64{4, 6}, ChunkShape: []uint64{3, 2}, ShardShape: []uint64{3, 6}, DataType: "int16", Filters: []CodecSpec{Transpose([]int{1, 0})}}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := NewMemoryStore()
			a, err := CreateArray(ctx, s, "a", c.spec, nil)
			if c.err != "" {
				if err == nil || !strings.Contains(err.Error(), c.err) {
					t.Fatalf("got %v, want an error containing %q", err, c.err)
				}
				if keys := storeKeys(t, s); len(keys) != 0 {
					t.Fatalf("stored %v", keys)
				}
				return
			}
			must(t, err)
			checkRoundTrip(t, a)
		})
	}

	// Stored by another program, the 3×2 layout opens, writes and reads.
	s := NewMemoryStore()
	must(t, s.Set(ctx, "a/zarr.json", []byte(`{"zarr_format": 3, "node_type": "array", "shape": [4, 6], "data_type": "int16",
		"chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
		"chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": 0,
		"codecs": [{"name": "transpose", "configuration": {"order": [1, 0]}}, {"name": "sharding_indexed", "configuration": {"chunk_shape": [3, 2],
			"codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
			"index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}], "index_location": "end"}}],
		"attributes": {}}`)))
	a, err := OpenArray(ctx, s, "a", nil)
	must(t, err)
	checkRoundTrip(t, a)
}

// checkRoundTrip writes distinct values to all of a and reads them back.
func checkRoundTrip(t *testing.T, a *Array) {
	t.Helper()
	ctx := context.Background()
	shape := a.Shape()
	vals := make([]int16, numElements(shape))
	for i := range vals {
		vals[i] = int16(i + 1)
	}
	data, err := FromSlice(shape, vals)
	must(t, err)
	must(t, a.Set(ctx, data))
	got, err := ReadSlice[int16](ctx, a, make([]uint64, len(shape)), shape)
	must(t, err)
	if !slices.Equal(got, vals) {
		t.Fatalf("read %v, want %v", got, vals)
	}
}

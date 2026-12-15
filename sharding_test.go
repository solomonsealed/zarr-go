package zarr

import (
	"context"
	"slices"
	"strings"
	"testing"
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

package zarr

import (
	"bytes"
	"context"
	"encoding/hex"
	"fmt"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

const (
	bytesFilter      = `{"name": "bytes", "configuration": {"endian": "little"}}`
	fixedScaleFilter = `{"name": "numcodecs.fixedscaleoffset", "configuration": {"offset": 1000, "scale": 10, "dtype": "<f8", "astype": "<i4"}}`
	deltaFilter      = `{"name": "numcodecs.delta", "configuration": {"dtype": "<i4"}}`
	astypeFilter     = `{"name": "numcodecs.astype", "configuration": {"encode_dtype": "<i4", "decode_dtype": "<f8"}}`
	quantize0Filter  = `{"name": "numcodecs.quantize", "configuration": {"digits": 0, "dtype": "<f8"}}`
	quantize1Filter  = `{"name": "numcodecs.quantize", "configuration": {"digits": 1, "dtype": "<f8"}}`
	packbitsFilter   = `{"name": "numcodecs.packbits", "configuration": {}}`
)

// shardsOf is a sharding codec with inner chunks of n elements.
func shardsOf(n int, codecs ...string) string {
	return fmt.Sprintf(`{"name": "sharding_indexed", "configuration": {"chunk_shape": [%d], "codecs": [%s], "index_codecs": [%s, {"name": "crc32c"}], "index_location": "end"}}`, n, strings.Join(codecs, ", "), bytesFilter)
}

// openChunk opens an array of n elements in one chunk, stored as chunk (nil
// for none).
func openChunk(t *testing.T, dataType, fill string, n int, chunk []byte, codecs ...string) (*Array, *MemoryStore) {
	t.Helper()
	ctx, st := context.Background(), NewMemoryStore()
	doc := fmt.Sprintf(`{"shape": [%d], "data_type": %q, "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [%[1]d]}}, "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": %[3]s, "codecs": [%s], "attributes": {}, "zarr_format": 3, "node_type": "array", "storage_transformers": []}`, n, dataType, fill, strings.Join(codecs, ", "))
	if err := st.Set(ctx, "a/zarr.json", []byte(doc)); err != nil {
		t.Fatal(err)
	}
	if chunk != nil {
		if err := st.Set(ctx, "a/c/0", chunk); err != nil {
			t.Fatal(err)
		}
	}
	a, err := OpenArray(ctx, st, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	return a, st
}

func elements[T Scalar](t *testing.T, vals ...T) *NDArray {
	t.Helper()
	a, err := FromSlice([]uint64{uint64(len(vals))}, vals)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// bitsOf returns the bits of b, most significant first.
func bitsOf(b ...byte) []bool {
	out := make([]bool, 8*len(b))
	for i := range out {
		out[i] = b[i/8]&(0x80>>(i%8)) != 0
	}
	return out
}

func readAll(t *testing.T, a *Array) *NDArray {
	t.Helper()
	got, err := a.ReadAll(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestShardFillAfterFilter: a sharding codec behind a numcodecs filter reads
// a missing inner chunk as the array's fill value converted to the filter's
// output type, not as the filtered fill value, and leaves out the inner
// chunks equal to it by value. The shards are those zarr-python 3.4.1 with
// numcodecs 0.17.1 writes for the same zarr.json and data.
func TestShardFillAfterFilter(t *testing.T) {
	const missing = "ffffffffffffffffffffffffffffffff"
	for _, c := range []struct {
		name, dataType, fill string
		data                 *NDArray
		shard                string
		codecs               []string
	}{
		{"filtered to the fill value", "float64", `0.0`, elements(t, 1000.0, 1000, 5, 6),
			"22d9ffff2cd9ffff" + missing + "000000000000000008000000000000006379cc8d", []string{fixedScaleFilter, shardsOf(2, bytesFilter)}},
		{"filtered from the fill value", "float64", `0.0`, elements(t, 0.0, 0, 5, 6),
			"f0d8fffff0d8ffff22d9ffff2cd9ffff000000000000000008000000000000000800000000000000080000000000000012a46c81", []string{fixedScaleFilter, shardsOf(2, bytesFilter)}},
		{"no integer is 0.5", "float64", `0.5`, elements(t, 1000.0, 1000, 5, 6),
			"000000000000000022d9ffff2cd9ffff000000000000000008000000000000000800000000000000080000000000000012a46c81", []string{fixedScaleFilter, shardsOf(2, bytesFilter)}},
		{"no integer is NaN", "float64", `"NaN"`, elements(t, 1000.0, 1000, 5, 6),
			"000000000000000022d9ffff2cd9ffff000000000000000008000000000000000800000000000000080000000000000012a46c81", []string{fixedScaleFilter, shardsOf(2, bytesFilter)}},
		{"astype truncates 2.5", "float64", `2.5`, elements(t, 2.0, 2, 5, 6),
			"02000000020000000500000006000000000000000000000008000000000000000800000000000000080000000000000012a46c81", []string{astypeFilter, shardsOf(2, bytesFilter)}},
		{"quantize rounds 0.4 to 0", "float64", `0.4`, elements(t, 0.0, 0, 5, 6),
			"00000000000000000000000000000000000000000000144000000000000018400000000000000000100000000000000010000000000000001000000000000000da136a9d", []string{quantize0Filter, shardsOf(2, bytesFilter)}},
		{"packbits, bytes 0, 1, 1", "bool", `true`, elements(t, bitsOf(1, 1)...),
			"0000000000000000000100000000000000" + missing + missing + "7bb2751d", []string{packbitsFilter, shardsOf(1, bytesFilter)}},
		{"two filters", "float64", `0.0`, elements(t, 1000.0, 1000, 1000.3, 1000.7),
			"0300000004000000" + missing + "000000000000000008000000000000006379cc8d", []string{fixedScaleFilter, deltaFilter, shardsOf(2, bytesFilter)}},
		{"delta", "int32", `5`, elements[int32](t, 5, 10, 13, 17),
			"0300000004000000" + missing + "000000000000000008000000000000006379cc8d", []string{deltaFilter, shardsOf(2, bytesFilter)}},
		// scale_offset does transform the fill value: 9 is stored as 12.
		{"scale_offset", "int16", `9`, elements[int16](t, 9, 9, 5, 6),
			"00000300" + missing + "00000000000000000400000000000000d4ffeaee", []string{`{"name": "scale_offset", "configuration": {"offset": 5, "scale": 3}}`, shardsOf(2, bytesFilter)}},
	} {
		t.Run(c.name, func(t *testing.T) {
			ctx, n := context.Background(), len(c.data.Data)/c.data.DataType.Size
			shard, err := hex.DecodeString(c.shard)
			if err != nil {
				t.Fatal(err)
			}
			a, _ := openChunk(t, c.dataType, c.fill, n, shard, c.codecs...)
			if got := readAll(t, a); !bytes.Equal(got.Data, c.data.Data) {
				t.Errorf("zarr-python's shard of % x reads as % x", c.data.Data, got.Data)
			}
			a, st := openChunk(t, c.dataType, c.fill, n, nil, c.codecs...)
			if err := a.Set(ctx, c.data); err != nil {
				t.Fatal(err)
			}
			if got, _, _ := st.Get(ctx, "a/c/0", ByteRange{}); !bytes.Equal(got, shard) {
				t.Errorf("wrote %x, zarr-python writes %s", got, c.shard)
			}
		})
	}
}

// TestShardWithoutInnerChunks: data can encode to the shard's fill value
// everywhere without being the array's. Its chunk is stored, as a shard
// whose index marks every inner chunk missing; zarr-python 3.4.1 reads the
// two shards below as the data, though it stores no chunk itself and loses
// it. Data that decodes to the array's fill value leaves no chunk.
func TestShardWithoutInnerChunks(t *testing.T) {
	ctx := context.Background()
	empty := strings.Repeat("ff", 32) + "43aba862"
	for _, c := range []struct {
		name, dataType, fill string
		data, want           *NDArray
		shard                string // "-": any
		codecs               []string
	}{
		{"delta", "int32", `5`, elements[int32](t, 5, 10, 15, 20), nil, empty, []string{deltaFilter, shardsOf(2, bytesFilter)}},
		{"fixedscaleoffset", "float64", `0.0`, elements(t, 1000.0, 1000, 1000, 1000), nil, empty, []string{fixedScaleFilter, shardsOf(2, bytesFilter)}},
		{"a checksum after", "int32", `5`, elements[int32](t, 5, 10, 15, 20), nil, "-", []string{deltaFilter, shardsOf(2, bytesFilter), `{"name": "crc32c"}`}},
		{"inside a shard", "int32", `5`, elements[int32](t, 5, 10, 15, 20, 1, 2, 3, 4), nil, "-", []string{shardsOf(4, deltaFilter, shardsOf(2, bytesFilter))}},
		{"rounded to the fill value", "float64", `0.5`, elements(t, 0.51, 0.5, 0.49, 0.5), elements(t, 0.5, 0.5, 0.5, 0.5), "", []string{quantize1Filter, shardsOf(2, bytesFilter)}},
	} {
		t.Run(c.name, func(t *testing.T) {
			want, n := c.want, len(c.data.Data)/c.data.DataType.Size
			if want == nil {
				want = c.data
			}
			a, st := openChunk(t, c.dataType, c.fill, n, nil, c.codecs...)
			if err := a.Set(ctx, c.data); err != nil {
				t.Fatal(err)
			}
			if got, _, _ := st.Get(ctx, "a/c/0", ByteRange{}); c.shard != "-" && hex.EncodeToString(got) != c.shard {
				t.Errorf("stored %x, want %s", got, c.shard)
			}
			if got := readAll(t, a); !bytes.Equal(got.Data, want.Data) {
				t.Errorf("wrote % x, reads % x", c.data.Data, got.Data)
			}
			// Writing part of the chunk reads the shard first.
			first, err := a.Get(ctx, Slice(0, 1))
			if err != nil {
				t.Fatal(err)
			}
			if err := a.Set(ctx, first, Slice(0, 1)); err != nil {
				t.Fatal(err)
			}
			if got := readAll(t, a); !bytes.Equal(got.Data, want.Data) {
				t.Errorf("after writing one element of % x, reads % x", c.data.Data, got.Data)
			}
		})
	}
}

// TestShardAfterFilterKeepsValues: an array reads the same with a sharding
// codec behind its filters as with none, whatever encodes to a fill value.
func TestShardAfterFilterKeepsValues(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		name, filter, dataType, fill string
		vals                         *NDArray
		inner                        int
	}{
		{"fixedscaleoffset", fixedScaleFilter, "float64", `0.0`, elements(t, 0.0, 1000, 1000.1, 5), 2},
		{"fixedscaleoffset -10000", fixedScaleFilter, "float64", `-10000.0`, elements(t, 0.0, -10000, 0.1), 2},
		{"fixedscaleoffset NaN", fixedScaleFilter, "float64", `"NaN"`, elements(t, 1000.0, 1000.1, 5), 2},
		{"delta", deltaFilter, "int32", `5`, elements[int32](t, 5, 10, 15, 20, 0), 2},
		{"astype", astypeFilter, "float64", `2.5`, elements(t, 2.5, 2, 3), 2},
		{"quantize", quantize0Filter, "float64", `0.4`, elements(t, 0.4, 0, 1), 2},
		{"packbits", packbitsFilter, "bool", `true`, elements(t, true, false), 1},
		// These two transform the fill value, and round or clamp it.
		{"scale_offset", `{"name": "scale_offset", "configuration": {"offset": 1000, "scale": 10}}`, "float64", `0.1`, elements(t, 0.1, 0.1000000000000227, 5), 2},
		{"cast_value", `{"name": "cast_value", "configuration": {"data_type": "int16", "out_of_range": "clamp"}}`, "float64", `1e10`, elements(t, 1e10, 40000, 5), 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			for _, layout := range []struct{ plain, sharded []string }{
				{[]string{c.filter, bytesFilter}, []string{c.filter, shardsOf(c.inner, bytesFilter)}},
				{[]string{shardsOf(4, c.filter, bytesFilter)}, []string{shardsOf(4, c.filter, shardsOf(c.inner, bytesFilter))}},
			} {
				rng := rand.New(rand.NewSource(1))
				size := c.vals.DataType.Size
				for i := range 300 {
					plain, _ := openChunk(t, c.dataType, c.fill, 8, nil, layout.plain...)
					sharded, _ := openChunk(t, c.dataType, c.fill, 8, nil, layout.sharded...)
					var wrote []string
					for range 2 {
						// Runs of one value, or of the multiples of the first
						// (which delta makes a run), over part of the chunk.
						lo, k := rng.Intn(8), rng.Intn(len(c.vals.Data)/size)
						data := make([]byte, 0, 8*size)
						for j := lo; j < 8; j++ {
							if rng.Intn(6) == 0 {
								k = rng.Intn(len(c.vals.Data) / size)
							} else if c.filter == deltaFilter && k < 3 {
								k++
							}
							data = append(data, c.vals.Data[k*size:(k+1)*size]...)
						}
						hi := lo + rng.Intn(8-lo) + 1
						part := &NDArray{Shape: []uint64{uint64(hi - lo)}, DataType: c.vals.DataType, Data: data[:(hi-lo)*size]}
						wrote = append(wrote, fmt.Sprintf("[%d:%d] = % x", lo, hi, part.Data))
						for _, a := range []*Array{plain, sharded} {
							if err := a.Set(ctx, part, Slice(int64(lo), int64(hi))); err != nil {
								t.Fatal(err)
							}
						}
					}
					if want, got := readAll(t, plain), readAll(t, sharded); !slices.Equal(want.Data, got.Data) {
						t.Fatalf("round %d: after %s reads\n% x, without the sharding codec\n% x", i, strings.Join(wrote, ", "), got.Data, want.Data)
					}
				}
			}
		})
	}
}

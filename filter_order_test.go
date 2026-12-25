package zarr

import (
	"bytes"
	"context"
	"encoding/hex"
	"fmt"
	"math"
	"testing"
)

// numcodecs takes a chunk's bytes as a filter's dtype, byte order included
// (#120). If that is not the data's (Zarr v2), the filter computes on the
// elements with their bytes reversed. The chunks are those zarr-python 3.4.1
// with numcodecs 0.17.1 writes, and it returns the values from them, unless
// read says otherwise.
func TestFilterDTypeByteOrder(t *testing.T) {
	ctx := context.Background()
	ints := []int32{255, 256, 1000, 70000}
	const square = `"shape":[2,2],"chunks":[2,2],"order":"F"`
	for _, c := range []struct {
		name, layout, dtype, filters string
		values                       any
		chunk                        string // in hex
		read                         any
	}{
		{"delta", "", "<i4", `{"id":"delta","dtype":">i4","astype":">i4"}`, ints, "ff00000001010000e8020000880e0100", nil},
		{"delta-to-wider", "", ">i4", `{"id":"delta","dtype":"<i4","astype":">i8"}`, ints, "ffffffffff0000000000000001010000ffffffffe8020000ffffffff880e0100", nil},
		// Without astype the output has the dtype's byte order. Without a
		// mark that is the machine's: little-endian, as zarr-go takes it.
		{"delta-without-astype", "", ">i4", `{"id":"delta","dtype":"i4"}`, ints, "000000ff00000101000002e800010e88", nil},
		// So is an output type without a mark, also if the dtype has the
		// data's byte order.
		{"delta-to-unmarked", "", ">i4", `{"id":"delta","dtype":">i4","astype":"i4"}`, ints, "ff00000001000000e8020000880d0100", nil},
		{"astype-to-unmarked", "", ">i4", `{"id":"astype","encode_dtype":"int64","decode_dtype":">i4"}`, ints, "ff000000000000000001000000000000e8030000000000007011010000000000", nil},
		// Reversed, 256, 1, 2 and 3 are 1, 256, 512 and 768. Their
		// differences do not fit an int8, so numcodecs loses them.
		{"delta-to-narrower", "", ">i2", `{"id":"delta","dtype":"<i2","astype":"|i1"}`, []int16{256, 1, 2, 3}, "01ff0000", []int16{256, 0, 0, 0}},
		{"delta-uint-on-float", "", "<f4", `{"id":"delta","dtype":">u4","astype":"<u4"}`, []float32{1.5, -2, 0.1, 280.55}, "3fc000008140ffff7dcbcccd06c07998", nil},
		{"delta-int-on-datetime", "", ">M8[s]", `{"id":"delta","dtype":"<i8","astype":"<i8"}`, []int64{0, 1000, -5, 86400}, "000000000000000000000000000003e8fffffffffffffc130100000000015184", nil},
		{"fixedscaleoffset", "", ">i2", `{"id":"fixedscaleoffset","scale":1,"offset":5,"dtype":"<i2","astype":">i4"}`, []int16{1, 2, -300, 7}, "000000fb000001fbffffd4f9000006fb", nil},
		// Reversed, 1.13 is about -3.6e14, which has no digits to drop, and
		// -300 and 7 are so small that numcodecs rounds them to 0.
		{"quantize", "", "<f4", `{"id":"quantize","digits":1,"dtype":">f4","astype":">f4"}`, []float32{1.13, 2.57, -300, 7}, "d7a3903fe17a24400000000000000000", []float32{1.13, 2.57, 0, 0}},
		{"quantize-to-wider", "", ">f4", `{"id":"quantize","digits":1,"dtype":"<f4","astype":">f8"}`, []float32{1.13, 2.57, -300, 7}, "c2f47207e0000000c42f44880000000000000000000000000000000000000000", []float32{1.13, 2.57, 0, 0}},
		{"astype", "", "<i4", `{"id":"astype","encode_dtype":"<i8","decode_dtype":">i4"}`, ints, "000000ffffffffff0000010000000000000003e8ffffffff0001117000000000", nil},
		// Reversed, 281.12888 and 287.25 are NaNs, whose bits have to last.
		{"astype-to-itself", "", ">f4", `{"id":"astype","encode_dtype":">f4","decode_dtype":"<f4"}`, []float32{1.5, math.Float32frombits(0x438c907f), -2, 0.1}, "0000c03f7f908c43000000c0cdcccc3d", nil},
		{"astype-half-to-single", "", "<f2", `{"id":"astype","encode_dtype":"<f4","decode_dtype":">f2"}`, []float32{1.5, 287.25, -287.25, 0.1}, "000078360080ab7f0080bb7f00c0c544", nil},
		{"astype-half-to-double", "", ">f2", `{"id":"astype","encode_dtype":"<f8","decode_dtype":"<f2"}`, []float32{1.5, 287.25, -287.25, 0.1}, "000000000000cf3e000000000070f57f000000000070f77f0000000000b89840", nil},
		// The data of a later filter has the byte order the one before it
		// writes, not the array's.
		{"after-a-filter", "", "<f8", `{"id":"fixedscaleoffset","scale":10,"offset":0,"dtype":"<f8","astype":">i4"},{"id":"delta","dtype":"<i4","astype":"<i4"}`, []float64{0.5, 1, -100, 7000}, "0000000500000005fffffc0e01011457", nil},
		{"after-shuffle", "", ">i4", `{"id":"shuffle","elementsize":2},{"id":"delta","dtype":"<i4","astype":"<i4"}`, ints, "000000010003001000fc00ef00e90070", nil},
		{"after-a-filter-and-shuffle", "", "<i4", `{"id":"astype","encode_dtype":">i4","decode_dtype":"<i4"},{"id":"shuffle","elementsize":4},{"id":"delta","dtype":"<i4","astype":"<i4"}`, ints, "000000000000000100010310ffffe45f", nil},
		{"fortran-order", square, ">i4", `{"id":"delta","dtype":"<i4","astype":"<i4"}`, ints, "000000ff000003e90000fe1700011070", nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			layout, key := c.layout, "a/0.0"
			if layout == "" {
				layout, key = `"shape":[4],"chunks":[4],"order":"C"`, "a/0"
			}
			doc := fmt.Sprintf(`{%s,"dtype":%q,"fill_value":null,"filters":[%s],"dimension_separator":".","compressor":null,"zarr_format":2}`, layout, c.dtype, c.filters)
			checkFilterChunk(t, ctx, "a/.zarray", doc, key, c.values, c.chunk, c.read)
		})
	}
	// Zarr v3 data has no byte order. zarr-python still notes the one its
	// array had in memory when it was created, here from ">i4" data, but the
	// chunk was computed on the numbers themselves. zarr-go also takes a
	// document without a bytes codec, for little-endian chunks.
	for name, codecs := range map[string]string{
		"v3":               `{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":5,"scale":1,"astype":"<i8","dtype":">i4"}},{"name":"bytes","configuration":{"endian":"little"}}`,
		"v3-without-bytes": `{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":5,"scale":1,"astype":">i8","dtype":">i4"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			doc := `{"shape":[4],"data_type":"int32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,` +
				`"codecs":[` + codecs + `],"attributes":{},"zarr_format":3,"node_type":"array","storage_transformers":[]}`
			checkFilterChunk(t, ctx, "a/zarr.json", doc, "a/c/0", ints, "fa00000000000000fb00000000000000e3030000000000006b11010000000000", nil)
		})
	}
}

// NumPy's astype between its float types, NaN bits included (NumPy 2.5.4).
func TestCastNaN(t *testing.T) {
	for _, c := range []struct {
		from, to string
		in, out  []uint64
	}{
		{"float16", "float16", []uint64{0x7e01, 0x7c01, 0xfd55}, []uint64{0x7e01, 0x7c01, 0xfd55}},
		{"float16", "float32", []uint64{0x7e01, 0x7c01, 0xfd55}, []uint64{0x7fc02000, 0x7f802000, 0xffaaa000}},
		{"float16", "float64", []uint64{0x7e01, 0x7c01, 0xfd55}, []uint64{0x7ff8040000000000, 0x7ff0040000000000, 0xfff5540000000000}},
		{"float32", "float16", []uint64{0x7fc02001, 0x7f800001, 0xffaaa000}, []uint64{0x7e01, 0x7c01, 0xfd55}},
		{"float32", "float32", []uint64{0x7fc02001, 0x7f800001, 0xffaaa000}, []uint64{0x7fc02001, 0x7f800001, 0xffaaa000}},
		{"float32", "float64", []uint64{0x7fc02001, 0x7f800001, 0xffaaa000}, []uint64{0x7ff8040020000000, 0x7ff8000020000000, 0xfffd540000000000}},
		{"float64", "float16", []uint64{0x7ff8040000000001, 0x7ff0000000000001, 0xfff5540000000000}, []uint64{0x7e01, 0x7c01, 0xfd55}},
		{"float64", "float32", []uint64{0x7ff8040000000001, 0x7ff0000000000001, 0xfff5540000000000}, []uint64{0x7fc02000, 0x7fc00000, 0xffeaa000}},
		{"float64", "float64", []uint64{0x7ff8040000000001, 0x7ff0000000000001, 0xfff5540000000000}, []uint64{0x7ff8040000000001, 0x7ff0000000000001, 0xfff5540000000000}},
	} {
		from, to := MustDataType(c.from), MustDataType(c.to)
		a := &NDArray{Shape: []uint64{uint64(len(c.in))}, DataType: from, Data: make([]byte, len(c.in)*from.Size)}
		for i, v := range c.in {
			putUint(a.Data[i*from.Size:(i+1)*from.Size], v)
		}
		got := castArray(a, from, to)
		for i, want := range c.out {
			if v := getUint(got.Data[i*to.Size:], to.Size); v != want {
				t.Errorf("%s %#x to %s: %#x, want %#x", c.from, c.in[i], c.to, v, want)
			}
		}
	}
}

// checkFilterChunk checks that writing values to the array doc describes
// gives the chunk, and that the chunk reads as read (nil: as values).
func checkFilterChunk(t *testing.T, ctx context.Context, meta, doc, key string, values any, chunk string, read any) {
	t.Helper()
	store := NewMemoryStore()
	must(t, store.Set(ctx, meta, []byte(doc)))
	a, err := OpenArray(ctx, store, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	data, err := FromValues(a.Shape(), a.DataType(), values)
	if err != nil {
		t.Fatal(err)
	}
	must(t, a.Set(ctx, data))
	if got, _, _ := store.Get(ctx, key, ByteRange{}); hex.EncodeToString(got) != chunk {
		t.Errorf("wrote %x, want %s", got, chunk)
	}
	want := data
	if read != nil {
		if want, err = FromValues(a.Shape(), a.DataType(), read); err != nil {
			t.Fatal(err)
		}
	}
	b, _ := hex.DecodeString(chunk)
	must(t, store.Set(ctx, key, b))
	got, err := a.ReadAll(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !got.DataType.Equal(a.DataType()) || !bytes.Equal(got.Data, want.Data) {
		t.Errorf("read %s % x, want % x", got.DataType, got.Data, want.Data)
	}
}

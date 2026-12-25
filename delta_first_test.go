package zarr

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"
)

// deltaDoc returns the key and the text of the metadata of a 1-D array "a" with
// the given filters, a JSON list. A Zarr v3 dataType has no byte order mark.
func deltaDoc(size, chunk int, dataType, fill, filters string) (key, doc string) {
	if strings.ContainsAny(dataType, "<>|") {
		return "a/.zarray", fmt.Sprintf(`{"shape":[%d],"chunks":[%d],"dtype":%q,"fill_value":%s,"order":"C","filters":[%s],"dimension_separator":".","compressor":null,"zarr_format":2}`, size, chunk, dataType, fill, filters)
	}
	return "a/zarr.json", fmt.Sprintf(`{"shape":[%d],"data_type":%q,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[%d]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":%s,"codecs":[%s],"attributes":{},"zarr_format":3,"node_type":"array","storage_transformers":[]}`, size, dataType, chunk, fill, filters)
}

const (
	deltaI2I1   = `{"id":"delta","dtype":"<i2","astype":"|i1"}`
	deltaV3I2I1 = `{"name":"numcodecs.delta","configuration":{"dtype":"<i2","astype":"|i1"}},{"name":"bytes","configuration":{"endian":"little"}}`
)

// numcodecs refuses a chunk if the astype of delta is a signed integer type
// that does not hold the first number (#125). The messages in the comments are
// those of zarr-python 3.4.1 with numcodecs 0.17.1.
func TestDeltaRefusesFirstNumber(t *testing.T) {
	ctx := context.Background()
	inf, nan := math.Inf(1), math.NaN()
	for _, c := range []struct {
		dataType, filters string
		values            any
		err               string
	}{
		// Python integer 300 out of bounds for int8
		{"<i2", deltaI2I1, []int16{300, 301, 302, 303}, "300 does not fit astype int8"},
		{"int16", deltaV3I2I1, []int16{300, 301, 302, 303}, "300 does not fit astype int8"},
		{"<i2", deltaI2I1, []int16{-129, 0, 0, 0}, "-129 does not fit astype int8"},
		{"<u2", `{"id":"delta","dtype":"<u2","astype":"|i1"}`, []uint16{300, 301, 302, 303}, "300 does not fit astype int8"},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"<i2"}`, []float64{1e9, 1e9, 1e9, 1e9}, "1e+09 does not fit astype int16"},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"|i1"}`, []float64{128, 0, 0, 0}, "128 does not fit astype int8"},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"|i1"}`, []float64{-129, 0, 0, 0}, "-129 does not fit astype int8"},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"<i8"}`, []float64{1 << 63, 0, 0, 0}, "9.223372036854776e+18 does not fit astype int64"},
		// cannot convert float NaN to integer, and the same for infinity
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"<i4"}`, []float64{nan, 5, 6, 7}, "NaN does not fit astype int32"},
		{"<f4", `{"id":"delta","dtype":"<f4","astype":"<i8"}`, []float32{float32(inf), 5, 6, 7}, "+Inf does not fit astype int64"},
		// A float16 -Inf would even come back from the smallest int64.
		{"<f2", `{"id":"delta","dtype":"<f2","astype":"<i8"}`, []float32{float32(-inf), float32(-inf), 0, 0}, "-Inf does not fit astype int64"},
		{"<M8[ns]", `{"id":"delta","dtype":"<M8[ns]","astype":"<i4"}`, []int64{1 << 31, 0, 0, 0}, "2147483648 does not fit astype int32"},
		// The filter takes 1.5 as an integer with the same bits.
		{"<f4", `{"id":"delta","dtype":"<i4","astype":"<i2"}`, []float32{1.5, 2, 3, 4}, "1069547520 does not fit astype int16"},
		// numcodecs' own example on data of the other byte order.
		{">i2", deltaI2I1, []int16{100, 102, 104, 106}, "25600 does not fit astype int8"},
		// What the filter before it hands over counts.
		{"<f8", `{"id":"fixedscaleoffset","scale":1,"offset":1000,"dtype":"<f8","astype":"<i4"},{"id":"delta","dtype":"<i4","astype":"|i1"}`, []float64{100, 101, 102, 103}, "-900 does not fit astype int8"},
		{"<i2", `{"id":"shuffle","elementsize":2},` + deltaI2I1, []int16{1, 2, 3, 4}, "513 does not fit astype int8"},
	} {
		t.Run(fmt.Sprint(c.dataType, " ", c.values, " ", c.err), func(t *testing.T) {
			store := NewMemoryStore()
			key, doc := deltaDoc(4, 4, c.dataType, "0", c.filters)
			must(t, store.Set(ctx, key, []byte(doc)))
			a, err := OpenArray(ctx, store, "a", nil)
			must(t, err)
			data, err := FromValues(a.Shape(), a.DataType(), c.values)
			must(t, err)
			if err := a.Set(ctx, data); err == nil || !strings.Contains(err.Error(), c.err) {
				t.Errorf("error %v, want one with %q", err, c.err)
			}
			if keys, _ := store.List(ctx, "a/"); len(keys) != 1 {
				t.Errorf("stored %v", keys)
			}
		})
	}
}

// Everything else that does not fit is cut off, as in numcodecs. The chunks
// are those of zarr-python 3.4.1, and what it reads from them.
func TestDeltaCutsOff(t *testing.T) {
	inf := math.Inf(1)
	for _, c := range []struct {
		dataType, filters string
		values            any
		chunk             string // in hex
		read              any
	}{
		{"<i2", deltaI2I1, []int16{-128, -1, 126, 127}, "807f7f01", nil},
		// A later difference.
		{"<i2", deltaI2I1, []int16{0, 300, 301, 2}, "002c01d5", []int16{0, 44, 45, 2}},
		// Only the fraction does not fit.
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"|i1"}`, []float64{127.9, 5, 6, 7}, "7f860101", []float64{127, 5, 6, 7}},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"|i1"}`, []float64{-128.9, 5, 6, 7}, "80850101", []float64{-128, -251, -250, -249}},
		// Unsigned and float types.
		{"<i2", `{"id":"delta","dtype":"<i2","astype":"|u1"}`, []int16{300, 301, 302, 303}, "2c010101", []int16{44, 45, 46, 47}},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"|u1"}`, []float64{math.NaN(), 5, 6, 7}, "00000101", []float64{0, 0, 1, 2}},
		{"<f8", `{"id":"delta","dtype":"<f8","astype":"<f4"}`, []float64{1e300, 1e300, 1e300, 1e300}, "0000807f000000000000000000000000", []float64{inf, inf, inf, inf}},
		// Other filters.
		{"<i2", `{"id":"astype","encode_dtype":"|i1","decode_dtype":"<i2"}`, []int16{300, 301, 302, 303}, "2c2d2e2f", []int16{44, 45, 46, 47}},
		{"<i2", `{"id":"fixedscaleoffset","scale":1,"offset":0,"dtype":"<i2","astype":"|i1"}`, []int16{300, 301, 302, 303}, "2c2d2e2f", []int16{44, 45, 46, 47}},
		{"<i2", `{"id":"astype","encode_dtype":"|i1","decode_dtype":"<i2"},{"id":"delta","dtype":"|i1","astype":"|i1"}`, []int16{300, 301, 302, 303}, "2c010101", []int16{44, 45, 46, 47}},
		{"<f8", `{"id":"fixedscaleoffset","scale":1,"offset":1000,"dtype":"<f8","astype":"<i4"},{"id":"delta","dtype":"<i4","astype":"|i1"}`, []float64{1100, 1101, 1102, 1103}, "64010101", nil},
		// numcodecs refuses to write these three. Unsigned numbers wrap around
		// and back, so it reads them from the chunk all the same.
		{"<u2", `{"id":"delta","dtype":"<u2","astype":"<i2"}`, []uint16{40000, 40001, 39999, 0}, "409c0100feffc163", nil},
		{"uint8", `{"name":"numcodecs.delta","configuration":{"dtype":"|u1","astype":"|i1"}}`, []uint8{200, 201, 199, 0}, "c801fe39", nil},
		{"<u2", `{"id":"delta","dtype":"<u2","astype":"|i1"}`, []uint16{65535, 65534, 65535, 0}, "ffff0101", nil},
	} {
		t.Run(fmt.Sprint(c.dataType, " ", c.filters, " ", c.values), func(t *testing.T) {
			meta, doc := deltaDoc(4, 4, c.dataType, "0", c.filters)
			key := "a/0"
			if meta == "a/zarr.json" {
				key = "a/c/0"
			}
			checkFilterChunk(t, t.Context(), meta, doc, key, c.values, c.chunk, c.read)
		})
	}
}

// A refused chunk stays as it was. A fill value that does not fit is refused
// only in a chunk that starts with it, so such an array can be created, opened
// and written. zarr-python 3.4.1 stores the same chunks and refuses the same
// writes.
func TestDeltaFirstNumberPlaces(t *testing.T) {
	ctx := context.Background()
	config := map[string]any{"dtype": "<i2", "astype": "|i1"}
	for _, spec := range []ArraySpec{
		{ZarrFormat: 2, DataType: "<i2", Filters: []CodecSpec{Codec("delta", config)}},
		{ZarrFormat: 3, DataType: "int16", Filters: []CodecSpec{Codec("numcodecs.delta", config)}},
	} {
		t.Run(fmt.Sprint("v", spec.ZarrFormat), func(t *testing.T) {
			spec.Shape, spec.ChunkShape, spec.FillValue, spec.Compressors = []uint64{12}, []uint64{4}, 300, []CodecSpec{}
			store := NewMemoryStore()
			_, err := CreateArray(ctx, store, "a", spec, nil)
			must(t, err)
			a, err := OpenArray(ctx, store, "a", &Options{Concurrency: 1})
			must(t, err)
			for _, w := range []struct {
				start   uint64
				values  []int16
				refused bool
				stored  string // afterwards
			}{
				// Without the numbers before them, 5 and 6 follow two times 300.
				{2, []int16{5, 6}, true, ""},
				{0, []int16{5, 6}, false, "0:05012600"},
				{0, []int16{300}, true, "0:05012600"},
				{3, []int16{7}, false, "0:050126db"},
				// Nothing but the fill value is not stored, and so not refused.
				{4, []int16{300, 300, 300, 300}, false, "0:050126db"},
				// As after other errors, chunks written before it stay.
				{4, []int16{8, 300, 300, 300, 300, 9}, true, "0:050126db 1:08240000"},
			} {
				data, err := FromValues([]uint64{uint64(len(w.values))}, a.DataType(), w.values)
				must(t, err)
				err = a.Write(ctx, []uint64{w.start}, data)
				if (err != nil) != w.refused || err != nil && !strings.Contains(err.Error(), "first number 300") {
					t.Errorf("%v at %d: error %v", w.values, w.start, err)
				}
				var stored []string
				for i := range uint64(3) {
					if b, ok, _ := store.Get(ctx, "a/"+a.Metadata().ChunkKeyEncoding.Key([]uint64{i}), ByteRange{}); ok {
						stored = append(stored, fmt.Sprintf("%d:%x", i, b))
					}
				}
				if s := strings.Join(stored, " "); s != w.stored {
					t.Errorf("%v at %d: stored %s, want %s", w.values, w.start, s, w.stored)
				}
			}
		})
	}

	// Behind shuffle, CreateArray tries delta on an empty chunk, which has no
	// first number.
	_, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{ZarrFormat: 2, Shape: []uint64{4}, ChunkShape: []uint64{4}, DataType: "<i2",
		Filters: []CodecSpec{Codec("shuffle", map[string]any{"elementsize": 2}), Codec("delta", config)}}, nil)
	must(t, err)

	// A shard is written as a whole or not at all.
	store := NewMemoryStore()
	a, err := CreateArray(ctx, store, "a", ArraySpec{Shape: []uint64{8}, ChunkShape: []uint64{4}, ShardShape: []uint64{8}, DataType: "int16",
		Filters: []CodecSpec{Codec("numcodecs.delta", config)}, Compressors: []CodecSpec{}}, nil)
	must(t, err)
	write := func(start uint64, values ...int16) error {
		data, err := FromValues([]uint64{uint64(len(values))}, a.DataType(), values)
		must(t, err)
		return a.Write(ctx, []uint64{start}, data)
	}
	must(t, write(0, 1, 2, 3, 4, 5, 6, 7, 8))
	before, _, _ := store.Get(ctx, "a/c/0", ByteRange{})
	if err := write(2, 1, 1, 300, 1, 1, 1); err == nil {
		t.Error("300 at the start of the second inner chunk is not refused")
	}
	if after, _, _ := store.Get(ctx, "a/c/0", ByteRange{}); string(after) != string(before) {
		t.Errorf("shard changed from %x to %x", before, after)
	}
}

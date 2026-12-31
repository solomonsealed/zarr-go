package zarr

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestArrayRead(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	a, err := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{4, 5}, ChunkShape: []uint64{3, 2}, DataType: "int32"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vals := make([]int32, 20)
	for i := range vals {
		vals[i] = int32(i)
	}
	data, _ := FromSlice([]uint64{4, 5}, vals)
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		start, count []uint64
		want         []int32
	}{
		{[]uint64{1, 2}, []uint64{2, 3}, []int32{7, 8, 9, 12, 13, 14}},
		{[]uint64{0, 0}, []uint64{4, 5}, vals},
		{[]uint64{3, 4}, []uint64{1, 1}, []int32{19}},
		{[]uint64{2, 1}, []uint64{0, 3}, []int32{}},
	} {
		got, err := a.Read(ctx, tc.start, tc.count)
		if err != nil {
			t.Errorf("Read(%v, %v): %v", tc.start, tc.count, err)
			continue
		}
		v, _ := got.Values()
		if !slices.Equal(got.Shape, tc.count) || !slices.Equal(v.([]int32), tc.want) {
			t.Errorf("Read(%v, %v) = %v %v", tc.start, tc.count, got.Shape, v)
		}
	}
	for _, tc := range []struct{ start, count []uint64 }{
		{[]uint64{0}, []uint64{1}},
		{[]uint64{0, 0}, []uint64{1}},
		{[]uint64{3, 0}, []uint64{2, 1}},
		{[]uint64{0, 5}, []uint64{1, 1}},
		{[]uint64{1, 0}, []uint64{math.MaxUint64, 1}}, // start+count wraps
	} {
		if _, err := a.Read(ctx, tc.start, tc.count); err == nil {
			t.Errorf("Read(%v, %v) accepted", tc.start, tc.count)
		}
	}
}

func TestDimensionNames(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	for _, tc := range []struct {
		spec ArraySpec
		want []string
	}{
		{ArraySpec{Shape: []uint64{2, 3}, DataType: "int8", DimensionNames: []string{"y", ""}}, []string{"y", ""}},
		{ArraySpec{Shape: []uint64{2, 3}, DataType: "int8"}, []string{"", ""}},
		{ArraySpec{ZarrFormat: 2, Shape: []uint64{2, 3}, DataType: "|i1"}, []string{"", ""}},
		{ArraySpec{Shape: []uint64{}, DataType: "int8"}, []string{}},
	} {
		a, err := CreateArray(ctx, st, "a", tc.spec, &CreateOptions{Overwrite: true})
		if err != nil {
			t.Fatal(err)
		}
		// Through the stored document, too.
		b, err := OpenArray(ctx, st, "a", nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, arr := range []*Array{a, b} {
			if got := arr.DimensionNames(); !slices.Equal(got, tc.want) {
				t.Errorf("%v: DimensionNames = %q, want %q", tc.spec.DimensionNames, got, tc.want)
			}
		}
	}
	if _, err := CreateArray(ctx, st, "b", ArraySpec{Shape: []uint64{2}, DataType: "int8", DimensionNames: []string{"x", "y"}}, nil); err == nil {
		t.Error("two names for one dimension accepted")
	}
}

func TestNDArrayCloneReshape(t *testing.T) {
	n, _ := FromSlice([]uint64{2, 3}, []int16{1, 2, 3, 4, 5, 6})
	c := n.Clone()
	c.Data[0], c.Shape[0] = 9, 6
	if n.Data[0] != 1 || n.Shape[0] != 2 {
		t.Errorf("Clone shares memory: %v %v", n.Shape, n.Data)
	}
	s, _ := FromStrings([]uint64{2}, []string{"a", "b"})
	cs := s.Clone()
	cs.Strings[0] = "z"
	if s.Strings[0] != "a" || cs.DataType.Name != "string" {
		t.Errorf("Clone of strings: %v %v", s.Strings, cs.DataType.Name)
	}

	shape := []uint64{3, 2}
	r, err := n.Reshape(shape)
	if err != nil {
		t.Fatal(err)
	}
	shape[0] = 7
	if !slices.Equal(r.Shape, []uint64{3, 2}) || !slices.Equal(n.Shape, []uint64{2, 3}) {
		t.Errorf("shapes: reshaped %v, original %v", r.Shape, n.Shape)
	}
	if v, _ := r.Values(); !slices.Equal(v.([]int16), []int16{1, 2, 3, 4, 5, 6}) {
		t.Errorf("reshaped values = %v", v)
	}
	r.Data[0] = 7 // the data is shared
	if n.Data[0] != 7 {
		t.Error("Reshape copied the data")
	}
	if _, err := n.Reshape([]uint64{4}); err == nil {
		t.Error("reshaped 6 elements to 4")
	}
	// 2^32 × 2^32 elements is 0 in uint64 arithmetic, which is not 0
	// elements; with a zero length it is.
	empty, _ := FromSlice([]uint64{0}, []int16{})
	if r, err := empty.Reshape([]uint64{1 << 32, 1 << 32}); err == nil {
		t.Errorf("reshaped 0 elements to %v", r.Shape)
	}
	if r, err := empty.Reshape([]uint64{0, 1 << 63}); err != nil || r.Len() != 0 {
		t.Errorf("0 elements to [0 2^63]: %v, %v", r, err)
	}
	scalar, _ := FromSlice([]uint64{}, []int16{5})
	if r, err := scalar.Reshape([]uint64{1, 1}); err != nil || r.Len() != 1 {
		t.Errorf("0-d to [1 1]: %v, %v", r, err)
	}
	if r, err := s.Reshape([]uint64{1, 2}); err != nil || !slices.Equal(r.Strings, []string{"a", "b"}) {
		t.Errorf("strings to [1 2]: %v, %v", r, err)
	}
}

func TestFloat64s(t *testing.T) {
	half, err := FromValues([]uint64{3}, MustDataType("float16"), []float64{0.5, -2, math.Inf(1)})
	if err != nil {
		t.Fatal(err)
	}
	dtt, err := ParseDataTypeJSON([]byte(`{"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}}`))
	if err != nil {
		t.Fatal(err)
	}
	dt, err := FromValues([]uint64{2}, dtt, []int64{-1, 86400})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		n    func() (*NDArray, error)
		want []float64
	}{
		{"bool", func() (*NDArray, error) { return FromSlice([]uint64{2}, []bool{true, false}) }, []float64{1, 0}},
		{"int8", func() (*NDArray, error) { return FromSlice([]uint64{2}, []int8{-128, 127}) }, []float64{-128, 127}},
		{"uint64", func() (*NDArray, error) { return FromSlice([]uint64{1}, []uint64{1 << 63}) }, []float64{1 << 63}},
		{"float32", func() (*NDArray, error) { return FromSlice([]uint64{1}, []float32{-1.5}) }, []float64{-1.5}},
		{"float16", func() (*NDArray, error) { return half, nil }, []float64{0.5, -2, math.Inf(1)}},
		{"datetime64", func() (*NDArray, error) { return dt, nil }, []float64{-1, 86400}},
	} {
		n, err := tc.n()
		if err != nil {
			t.Fatal(err)
		}
		got, err := n.Float64s()
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, %v", tc.name, got, err)
		}
	}
	s, _ := FromStrings([]uint64{1}, []string{"x"})
	c, _ := FromSlice([]uint64{1}, []complex64{1})
	for _, n := range []*NDArray{s, c} {
		if _, err := n.Float64s(); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: %v", n.DataType.Name, err)
		}
	}
	bad := &NDArray{Shape: []uint64{3}, DataType: MustDataType("int16"), Data: make([]byte, 4)}
	if _, err := bad.Float64s(); err == nil {
		t.Error("4 bytes accepted as 3 int16 values")
	}
}

// identityCodec is a bytes-to-bytes codec that returns its input.
type identityCodec struct{}

func (identityCodec) Encode(in []byte) ([]byte, error) { return in, nil }
func (identityCodec) Decode(in []byte) ([]byte, error) { return in, nil }

// oneChunk returns an n × n array of one chunk with the given data type
// and codecs, over a source that hands out the bytes it stores, holding a
// smooth field (i for uint8).
func oneChunk(t testing.TB, n int, dtype, codecs string) (*Array, *mapChunks, *NDArray) {
	doc := fmt.Sprintf(`{"zarr_format":3,"node_type":"array","shape":[%[1]d,%[1]d],"data_type":%[2]q,
		"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[%[1]d,%[1]d]}},
		"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":%[3]s}`, n, dtype, codecs)
	src := &mapChunks{}
	a, err := NewArray([]byte(doc), src, nil)
	if err != nil {
		t.Fatal(err)
	}
	shape := []uint64{uint64(n), uint64(n)}
	var data *NDArray
	if dtype == "uint8" {
		vals := make([]uint8, n*n)
		for i := range vals {
			vals[i] = uint8(i)
		}
		data, err = FromSlice(shape, vals)
	} else {
		vals := make([]float32, n*n)
		for i := range vals {
			y, x := float64(i/n), float64(i%n)
			vals[i] = float32(500 + 120*math.Sin(x/90)*math.Cos(y/130) + float64(i*7919%13)/16)
		}
		data, err = FromSlice(shape, vals)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Write(context.Background(), []uint64{0, 0}, data); err != nil {
		t.Fatal(err)
	}
	return a, src, data
}

// A decoded chunk never shares the bytes a store or codec holds, and is
// not copied again when a decompressor made it.
func TestDecodedChunkOwnership(t *testing.T) {
	ctx := context.Background()
	RegisterBytesCodec("test.identity", func(json.RawMessage, int) (BytesCodec, error) { return identityCodec{}, nil })
	const zstd = `{"name":"zstd","configuration":{"level":0,"checksum":false}}`
	for _, tc := range []struct {
		name, dtype, codecs string
		// decompressed: the last codec to decode is a decompressor, so
		// its output is not copied: reading the chunk allocates less than
		// twice its size.
		decompressed bool
	}{
		{"bytes", "float32", `[{"name":"bytes","configuration":{"endian":"little"}}]`, false},
		{"big endian", "float32", `[{"name":"bytes","configuration":{"endian":"big"}}]`, false},
		// No byte order to swap.
		{"big endian uint8", "uint8", `[{"name":"bytes","configuration":{"endian":"big"}}]`, false},
		{"crc32c", "float32", `[{"name":"bytes"},{"name":"crc32c"}]`, false},
		{"shuffle of bytes", "uint8", `[{"name":"bytes"},{"name":"numcodecs.shuffle","configuration":{"elementsize":1}}]`, false},
		{"other codec", "float32", `[{"name":"bytes"},{"name":"test.identity"}]`, false},
		{"other codec, zstd", "float32", `[{"name":"bytes"},{"name":"test.identity"},` + zstd + `]`, false},
		{"zstd", "float32", `[{"name":"bytes"},` + zstd + `]`, true},
		{"zstd, crc32c", "float32", `[{"name":"bytes"},` + zstd + `,{"name":"crc32c"}]`, true},
		{"crc32c, zstd", "float32", `[{"name":"bytes"},{"name":"crc32c"},` + zstd + `]`, true},
		{"big endian zstd", "float32", `[{"name":"bytes","configuration":{"endian":"big"}},` + zstd + `]`, true},
		{"big endian uint8 zstd", "uint8", `[{"name":"bytes","configuration":{"endian":"big"}},` + zstd + `]`, true},
		{"blosc", "float32", `[{"name":"bytes"},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":4,"blocksize":0}}]`, true},
		{"zstd, other codec", "float32", `[{"name":"bytes"},` + zstd + `,{"name":"test.identity"}]`, true},
	} {
		a, src, want := oneChunk(t, 512, tc.dtype, tc.codecs)
		before := slices.Clone(src.m["[0 0]"])
		var c *NDArray
		var err error
		n := allocated(func() { c, err = a.ReadChunk(ctx, []uint64{0, 0}) })
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !slices.Equal(c.Data, want.Data) {
			t.Fatalf("%s: read other values", tc.name)
		}
		for i := range c.Data {
			c.Data[i] ^= 0xff
		}
		if !slices.Equal(src.m["[0 0]"], before) {
			t.Errorf("%s: changing the chunk read changed the stored chunk", tc.name)
		}
		if size := uint64(len(c.Data)); tc.decompressed && n >= 2*size {
			t.Errorf("%s: reading a %d-byte chunk allocated %d bytes", tc.name, size, n)
		}
	}
}

// Reading copies uncompressed bytes once, from what the store returned to the
// result, and no result shares memory with the store.
func TestReadsCopyStoredBytesOnce(t *testing.T) {
	ctx := context.Background()
	const n = 256
	sharded := func(inner int, codecs string) string {
		return fmt.Sprintf(`{"name":"sharding_indexed","configuration":{"chunk_shape":[%d,%[1]d],"codecs":[%s],
			"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],"index_location":"end"}}`, inner, codecs)
	}
	const little, big = `{"name":"bytes","configuration":{"endian":"little"}}`, `{"name":"bytes","configuration":{"endian":"big"}}`
	points := make([][]int64, 2)
	for i := range int64(n * n) {
		points[0], points[1] = append(points[0], i/n), append(points[1], i%n)
	}
	mask := &NDArray{Shape: []uint64{n, n}, DataType: MustDataType("bool"), Data: bytes.Repeat([]byte{1}, n*n)}
	mask.Data[n*n-1] = 0 // a full mask reads the whole array
	for _, tc := range []struct {
		name, dtype, codecs string
		changed             bool // the codecs change the bytes, so they need a buffer
	}{
		{"bytes", "float32", little, false},
		{"crc32c", "float32", little + `,{"name":"crc32c"}`, false},
		{"big endian uint8", "uint8", big, false}, // no byte order to swap
		{"shard", "float32", sharded(64, little), false},
		{"nested shards", "float32", sharded(128, sharded(64, little)), false},
		{"shard, crc32c", "float32", sharded(64, little) + `,{"name":"crc32c"}`, true},
		{"big endian", "float32", big, true},
		{"big endian shard", "float32", sharded(64, big), true},
		{"transpose", "float32", `{"name":"transpose","configuration":{"order":[1,0]}},` + little, true},
	} {
		a, src, want := oneChunk(t, n, tc.dtype, `[`+tc.codecs+`]`)
		stored := src.m["[0 0]"]
		before := slices.Clone(stored)
		for name, read := range map[string]func() (*NDArray, error){
			"ReadAll":        func() (*NDArray, error) { return a.ReadAll(ctx) },
			"GetCoordinates": func() (*NDArray, error) { return a.GetCoordinates(ctx, points...) },
			"GetMask":        func() (*NDArray, error) { return a.GetMask(ctx, mask) },
			"ReadChunk":      func() (*NDArray, error) { return a.ReadChunk(ctx, []uint64{0, 0}) },
		} {
			var got *NDArray
			var err error
			used := allocated(func() { got, err = read() })
			if err != nil {
				t.Fatalf("%s, %s: %v", tc.name, name, err)
			}
			if !bytes.Equal(got.Data, want.Data[:len(got.Data)]) {
				t.Fatalf("%s, %s: read other values", tc.name, name)
			}
			if size := uint64(len(got.Data)); name == "ReadAll" && !tc.changed && used > size*3/2 {
				t.Errorf("%s: reading %d bytes allocated %d", tc.name, size, used)
			}
			for i := range got.Data {
				got.Data[i] ^= 0xff
			}
			if !bytes.Equal(stored, before) {
				t.Fatalf("%s, %s: changing the result changed the stored chunk", tc.name, name)
			}
		}
	}
}

func BenchmarkDecodeChunk(b *testing.B) {
	ctx := context.Background()
	for _, bc := range []struct{ name, codecs string }{
		{"bytes", `[{"name":"bytes"}]`},
		{"zstd", `[{"name":"bytes"},{"name":"zstd","configuration":{"level":0,"checksum":false}}]`},
		{"gzip", `[{"name":"bytes"},{"name":"gzip","configuration":{"level":5}}]`},
		{"blosc", `[{"name":"bytes"},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":4,"blocksize":0}}]`},
	} {
		a, _, data := oneChunk(b, 1000, "float32", bc.codecs)
		b.Run(bc.name+"/ReadChunk", func(b *testing.B) {
			b.SetBytes(int64(len(data.Data)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := a.ReadChunk(ctx, []uint64{0, 0}); err != nil {
					b.Fatal(err)
				}
			}
		})
		dst := make([]float32, 1000*1000)
		b.Run(bc.name+"/ReadInto", func(b *testing.B) {
			b.SetBytes(int64(len(data.Data)))
			b.ReportAllocs()
			for b.Loop() {
				if err := ReadInto(ctx, a, []uint64{0, 0}, []uint64{1000, 1000}, dst); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

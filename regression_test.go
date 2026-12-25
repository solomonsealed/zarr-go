package zarr

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

// allocated returns the bytes f allocates.
func allocated(f func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	f()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func rectilinearDoc(shape, chunkShapes string) []byte {
	return []byte(`{"zarr_format":3,"node_type":"array","shape":` + shape + `,"data_type":"int8",
		"chunk_grid":{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":` + chunkShapes + `}},
		"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"}]}`)
}

// Rectilinear chunk edges must cover the array (as zarr-python requires);
// reading past them used to loop forever.
func TestRectilinearEdgesMustCoverShape(t *testing.T) {
	if _, err := NewArray(rectilinearDoc("[10]", "[[3, 3]]"), &mapChunks{}, nil); err == nil {
		t.Error("edges summing to 6 accepted for a dimension of 10")
	}
	// Edges past the end (left by shrinking) are fine.
	a, err := NewArray(rectilinearDoc("[10]", "[[3, 3, [2, 3]]]"), &mapChunks{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Get(context.Background(), SliceStep(0, 10, 4)); err != nil {
		t.Error(err)
	}
	// Run lengths can declare more edges than memory holds, or overflow.
	for _, edges := range []string{"[[[1, 1099511627776]]]", "[[9223372036854775808, 9223372036854775808]]"} {
		var err error
		if n := allocated(func() { _, err = NewArray(rectilinearDoc("[10]", edges), &mapChunks{}, nil) }); err == nil || n > 1<<20 {
			t.Errorf("edges %s: %v, %d bytes allocated", edges, err, n)
		}
	}
}

// Shapes whose sizes overflow are refused when the array is opened,
// instead of wrapping around to small buffers.
func TestOversizedShapesAreRefused(t *testing.T) {
	doc := func(shape, chunks, codecs string) []byte {
		return []byte(`{"zarr_format":3,"node_type":"array","shape":` + shape + `,"data_type":"int8",
			"chunk_grid":{"name":"regular","configuration":{"chunk_shape":` + chunks + `}},
			"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":` + codecs + `}`)
	}
	bytesCodec := `[{"name":"bytes"}]`
	for _, d := range [][]byte{
		doc("[8589934592, 2147483648]", "[8589934592, 2147483648]", bytesCodec), // 2^64 elements
		doc("[18446744073709551615]", "[1]", bytesCodec),
		doc("[1152921504606846976]", "[1152921504606846976]", `[{"name":"sharding_indexed","configuration":{"chunk_shape":[1],
			"codecs":[{"name":"bytes"}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}}]`), // a 2^64-byte index
		[]byte(`{"zarr_format":2,"shape":[18446744073709551615],"chunks":[1],"dtype":"|i1","fill_value":0,
			"order":"C","filters":null,"compressor":null}`),
	} {
		if _, err := NewArray(d, &mapChunks{}, nil); err == nil {
			t.Errorf("accepted %s", d)
		}
	}
	// A wrapped-around shape no longer validates.
	n := &NDArray{Shape: []uint64{1 << 33, 1 << 31}, DataType: MustDataType("int8")}
	if _, err := n.Values(); err == nil {
		t.Error("Values of an array of 2^64 elements without data succeeded")
	}
}

// Selections too large to hold are an error, not a hang.
func TestHugeSelectionIsAnError(t *testing.T) {
	doc, err := ArraySpec{Shape: []uint64{1 << 40, 1 << 40}, ChunkShape: []uint64{1 << 10, 1 << 10}, DataType: "int8"}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewArray(doc, &mapChunks{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Get(context.Background()); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Errorf("Get of 2^80 elements: %v", err)
	}
	one, _ := FromSlice([]uint64{}, []int8{1})
	if err := a.Set(context.Background(), one); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Errorf("Set of 2^80 elements: %v", err)
	}
}

// Selections whose size fits in an int, but which the Go runtime cannot
// allocate, are an error, not a panic (#43).
func TestUnallocatableSelectionIsAnError(t *testing.T) {
	if !canAllocate([]uint64{maxAlloc}, MustDataType("int8")) || canAllocate([]uint64{maxAlloc + 1}, MustDataType("int8")) {
		t.Fatalf("canAllocate is not exact at maxAlloc = %d bytes", maxAlloc)
	}
	if canAllocate([]uint64{maxAlloc/16 + 1}, MustDataType("string")) {
		t.Errorf("canAllocate counts fewer than 16 bytes per string")
	}
	ctx := context.Background()
	for _, c := range []struct {
		dt string
		n  uint64
	}{
		{"int8", maxAlloc + 1},
		{"int8", 1 << 62},
		{"string", maxAlloc/16 + 1},
	} {
		t.Run(fmt.Sprintf("%s/%d", c.dt, c.n), func(t *testing.T) {
			a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{1 << 62}, ChunkShape: []uint64{1 << 20}, DataType: c.dt}, nil)
			if err != nil {
				t.Fatal(err)
			}
			one := a.FillValue()
			region := []uint64{c.n}
			for name, op := range map[string]func() error{
				"Get":       func() error { _, err := a.Get(ctx, Slice(0, int64(c.n))); return err },
				"Read":      func() error { _, err := a.Read(ctx, []uint64{0}, region); return err },
				"GetBlocks": func() error { _, err := a.GetBlocks(ctx, Slice(0, int64(c.n>>20+1))); return err },
				"ReadSlice": func() error { _, err := ReadSlice[int8](ctx, a, []uint64{0}, region); return err },
				"Set":       func() error { return a.Set(ctx, one, Slice(0, int64(c.n))) },
			} {
				if name == "ReadSlice" && c.dt != "int8" {
					continue
				}
				err := func() (err error) {
					defer func() {
						if r := recover(); r != nil {
							err = fmt.Errorf("panic: %v", r)
						}
					}()
					return op()
				}()
				if err == nil || !strings.Contains(err.Error(), "too large") {
					t.Errorf("%s of %d elements: %v", name, c.n, err)
				}
			}
		})
	}
}

// Size headers in chunks are checked against the bytes that follow them
// before anything that size is allocated.
func TestChunkSizeHeadersAreBounded(t *testing.T) {
	// A 17-byte zstd frame declaring 15 GiB of content.
	frame := []byte{0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0x00}
	frame = binary.LittleEndian.AppendUint64(frame, 15<<30)
	frame = append(frame, 0x01, 0x00, 0x00)
	// The same frame after a valid one.
	two := append(zstdFrame(t, []byte("abc")), frame...)
	// numcodecs' LZ4 header declaring 2 GiB.
	lz4 := []byte{0, 0, 0, 0x80, 0x00}
	for name, f := range map[string]func() error{
		"zstd":         func() error { _, err := unzstd(frame); return err },
		"zstd, second": func() error { _, err := unzstd(two); return err },
		"lz4":          func() error { _, err := unlz4Numcodecs(lz4); return err },
	} {
		var err error
		if n := allocated(func() { err = f() }); err == nil || n > 1<<20 {
			t.Errorf("%s: %v, %d MiB allocated", name, err, n>>20)
		}
	}
	// A vlen chunk declaring 2^24 strings in 8 bytes.
	doc, err := ArraySpec{Shape: []uint64{1 << 24}, DataType: "string", Compressors: []CodecSpec{}}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewArray(doc, &mapChunks{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vlen := binary.LittleEndian.AppendUint32(nil, 1<<24)
	vlen = binary.LittleEndian.AppendUint32(vlen, 0)
	_, spec := a.chunkSpec([]uint64{0})
	if n := allocated(func() { _, err = a.pipe.decode(context.Background(), vlen, spec) }); err == nil || n > 1<<20 {
		t.Errorf("vlen: %v, %d MiB allocated", err, n>>20)
	}
	// Highly compressible data still decodes.
	zeros := make([]byte, 64<<20)
	z := zstdFrame(t, zeros)
	if out, err := unzstd(z); err != nil || len(out) != len(zeros) {
		t.Errorf("%d bytes of zstd: %d bytes, %v", len(z), len(out), err)
	}
}

// A gzip, zlib or bz2 chunk is read no further than the size its array's
// chunks have. These decoders used to read whatever the stream held and
// compare sizes afterwards, so 30 KiB of chunk could allocate 32 MiB.
func TestDecompressionStopsAtTheChunkSize(t *testing.T) {
	ctx := context.Background()
	zeros := make([]byte, 32<<20)
	for _, c := range []struct {
		name   string
		codecs []CodecSpec
		bomb   func() ([]byte, error)
	}{
		{"gzip", []CodecSpec{Gzip(5)}, func() ([]byte, error) { return gzipBytes(zeros, 5) }},
		{"numcodecs.gzip", []CodecSpec{Codec("numcodecs.gzip", nil)}, func() ([]byte, error) { return gzipBytes(zeros, 5) }},
		{"numcodecs.zlib", []CodecSpec{Codec("numcodecs.zlib", nil)}, func() ([]byte, error) { return zlibBytes(zeros, 5) }},
		{"numcodecs.bz2", []CodecSpec{Codec("numcodecs.bz2", nil)}, func() ([]byte, error) { return bz2Compress(zeros, 1) }},
		{"shuffle, zlib", []CodecSpec{Codec("numcodecs.shuffle", nil), Codec("numcodecs.zlib", nil)}, func() ([]byte, error) { return zlibBytes(zeros, 5) }},
		{"gzip twice", []CodecSpec{Gzip(5), Gzip(5)}, func() ([]byte, error) {
			inner, err := gzipBytes(zeros, 5)
			if err != nil {
				return nil, err
			}
			return gzipBytes(inner, 5)
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			doc, err := ArraySpec{Shape: []uint64{8}, DataType: "uint16", Compressors: c.codecs}.Metadata()
			if err != nil {
				t.Fatal(err)
			}
			a, err := NewArray(doc, &mapChunks{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			_, spec := a.chunkSpec([]uint64{0})
			bomb, err := c.bomb()
			if err != nil {
				t.Fatal(err)
			}
			if n := allocated(func() { _, err = a.pipe.decode(ctx, bomb, spec) }); err == nil || n > 4<<20 {
				t.Errorf("a %d-byte chunk of %d zeros for 16-byte chunks: %v, %d KiB allocated", len(bomb), len(zeros), err, n>>10)
			}

			// A chunk of the right size still decodes.
			want, err := FromSlice(spec.Shape, []uint16{1, 2, 3, 4, 5, 6, 7, 8})
			if err != nil {
				t.Fatal(err)
			}
			chunk, err := a.pipe.encode(ctx, want, spec)
			if err != nil {
				t.Fatal(err)
			}
			got, err := a.pipe.decode(ctx, chunk, spec)
			if err != nil || !bytes.Equal(got.Data, want.Data) {
				t.Errorf("a %d-byte chunk of 16 bytes: %v", len(chunk), err)
			}
		})
	}
}

// tripled is a registered codec that writes three bytes for each byte.
type tripled struct{}

func (tripled) Encode(b []byte) ([]byte, error) { return bytes.Repeat(b, 3), nil }
func (tripled) Decode(b []byte) ([]byte, error) { return b[:len(b)/3], nil }

// The limit of a decompressor allows for what the codecs before it write:
// a Zarr v2 array filter after a bytes filter can write eight bytes for
// each byte of the chunk, and a registered codec any number.
func TestDecompressionAfterCodecsThatGrow(t *testing.T) {
	RegisterCodec("test.tripled", func(json.RawMessage, ChunkSpec) (any, error) { return tripled{}, nil })
	ctx := context.Background()
	const n = 100000
	v2 := func(dtype, filters, compressor string) string {
		return fmt.Sprintf(`{"zarr_format":2,"shape":[%d],"chunks":[%[1]d],"dtype":%q,"compressor":{"id":%q},"fill_value":null,"order":"C","filters":[%s]}`,
			n, dtype, compressor, filters)
	}
	custom, err := ArraySpec{Shape: []uint64{n}, DataType: "int8", Compressors: []CodecSpec{Codec("test.tripled", nil), Gzip(5)}}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	for name, doc := range map[string]string{
		"shuffle, astype i1 to i4, gzip": v2("|i1", `{"id":"shuffle","elementsize":1},{"id":"astype","encode_dtype":"<i4","decode_dtype":"|i1"}`, "gzip"),
		"shuffle, delta i1 to i8, zlib":  v2("|i1", `{"id":"shuffle","elementsize":1},{"id":"delta","dtype":"|i1","astype":"<i8"}`, "zlib"),
		"shuffle, astype i2 to i8, bz2":  v2("<i2", `{"id":"shuffle","elementsize":2},{"id":"astype","encode_dtype":"<i8","decode_dtype":"<i2"}`, "bz2"),
		"zlib, delta u1 to i8, gzip":     v2("|i1", `{"id":"zlib","level":1},{"id":"delta","dtype":"|u1","astype":"<i8"}`, "gzip"),
		"registered codec, gzip":         string(custom),
	} {
		t.Run(name, func(t *testing.T) {
			a, err := NewArray([]byte(doc), &mapChunks{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			_, spec := a.chunkSpec([]uint64{0})
			want := &NDArray{Shape: spec.Shape, DataType: spec.DataType, Data: make([]byte, n*spec.DataType.Size)}
			// Noise, which zlib does not make smaller.
			rand.NewChaCha8([32]byte{}).Read(want.Data)
			chunk, err := a.pipe.encode(ctx, want, spec)
			if err != nil {
				t.Fatal(err)
			}
			got, err := a.pipe.decode(ctx, chunk, spec)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.Data, want.Data) {
				t.Error("the chunk decodes to other data")
			}
		})
	}
}

func zstdFrame(t *testing.T, b []byte) []byte {
	t.Helper()
	z, err := zstdBytes(b, 19, true)
	if err != nil {
		t.Fatal(err)
	}
	return z
}

// Floats at 2^63 and 2^64 are out of range for int64 and uint64: their
// float64 bounds round up to them. Converting them was implementation
// defined (different on amd64 and arm64).
func TestCastValueAtIntegerLimits(t *testing.T) {
	ctx := context.Background()
	const two63, two64 = 9223372036854775808.0, 18446744073709551616.0
	for _, tc := range []struct {
		to, oor string
		in      []float64
		want    any // []int64, []uint64, or nil for an error
	}{
		{"int64", "", []float64{two63}, nil},
		{"int64", "", []float64{-two63, two63 - 1024}, []int64{math.MinInt64, math.MaxInt64 - 1023}},
		{"int64", "clamp", []float64{two63, -two63 - 4096}, []int64{math.MaxInt64, math.MinInt64}},
		{"int64", "wrap", []float64{two63, 1.5 * two64, -two63 - 4096, -1}, []int64{math.MinInt64, math.MinInt64, math.MaxInt64 - 4095, -1}},
		{"uint64", "", []float64{two64}, nil},
		{"uint64", "clamp", []float64{two64, -1}, []uint64{math.MaxUint64, 0}},
		{"uint64", "wrap", []float64{two64, -1, two64 + 16384, -3 * two64}, []uint64{0, math.MaxUint64, 16384, 0}},
		{"int8", "wrap", []float64{300, -129, 1e10}, []int64{44, 127, 0}},
	} {
		in, _ := FromSlice([]uint64{uint64(len(tc.in))}, tc.in)
		spec := ChunkSpec{Shape: in.Shape, DataType: in.DataType}
		c, err := NewCodec(CastValue(tc.to, "", tc.oor), spec)
		if err != nil {
			t.Fatal(err)
		}
		out, err := c.(ArrayToArrayCodec).Encode(ctx, in, spec)
		if tc.want == nil {
			if err == nil {
				t.Errorf("%v to %s accepted", tc.in, tc.to)
			}
			continue
		}
		if err != nil {
			t.Errorf("%v to %s (%s): %v", tc.in, tc.to, tc.oor, err)
			continue
		}
		var got any
		if tc.to == "uint64" {
			got, _ = Convert[uint64](out)
		} else {
			got, _ = Convert[int64](out)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%v to %s (%s) = %v, want %v", tc.in, tc.to, tc.oor, got, tc.want)
		}
	}
	// FromValues checks the same bounds.
	for _, tc := range []struct {
		dt string
		v  float64
		ok bool
	}{{"int64", two63, false}, {"int64", -two63, true}, {"uint64", two64, false}, {"uint64", two64 / 2, true}, {"int8", 128, false}, {"int8", -128, true}} {
		if _, err := FromValues([]uint64{1}, MustDataType(tc.dt), []float64{tc.v}); (err == nil) != tc.ok {
			t.Errorf("FromValues(%s, %v): %v", tc.dt, tc.v, err)
		}
	}
}

// The numcodecs filters that compute on elements refuse data that is not one
// real number per element. A delta filter on complex128 data used to panic
// while the array was opened, and on complex64 it summed the bit patterns.
func TestNumericFiltersRefuseOtherData(t *testing.T) {
	v2 := func(dtype, filter string) string {
		return `{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":` + dtype + `,"compressor":null,"fill_value":null,"order":"C","filters":[` + filter + `]}`
	}
	v3 := func(dtype, codec string) string {
		return `{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"` + dtype + `","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},` +
			`"chunk_key_encoding":{"name":"default"},"fill_value":[0,0],"codecs":[` + codec + `,{"name":"bytes","configuration":{"endian":"little"}}]}`
	}
	for name, doc := range map[string]string{
		"delta on complex128":            v2(`"<c16"`, `{"id":"delta","dtype":"<c16"}`),
		"delta on complex64":             v2(`"<c8"`, `{"id":"delta","dtype":"<c8"}`),
		"delta on fixed-length strings":  v2(`"<U4"`, `{"id":"delta","dtype":"<U4"}`),
		"delta on fixed-length bytes":    v2(`"|S9"`, `{"id":"delta","dtype":"|S9"}`),
		"delta on a struct":              v2(`[["a","<i8"],["b","<f8"]]`, `{"id":"delta","dtype":"|V16"}`),
		"delta to complex128":            v2(`"<f8"`, `{"id":"delta","dtype":"<f8","astype":"<c16"}`),
		"fixedscaleoffset on complex128": v2(`"<c16"`, `{"id":"fixedscaleoffset","offset":0,"scale":1,"dtype":"<c16","astype":"<i8"}`),
		"astype on complex128":           v2(`"<c16"`, `{"id":"astype","encode_dtype":"<f8","decode_dtype":"<c16"}`),
		"v3 delta on complex128":         v3("complex128", `{"name":"numcodecs.delta","configuration":{"dtype":"<c16"}}`),
		// Integers in another byte order than the elements are held in.
		"big-endian int64 on complex64":     v2(`"<c8"`, `{"id":"delta","dtype":">i8"}`),
		"int64 on big-endian complex64":     v2(`">c8"`, `{"id":"delta","dtype":"<i8"}`),
		"big-endian int64, both, complex64": v2(`">c8"`, `{"id":"delta","dtype":">i8"}`),
		"big-endian int64 on bytes":         v2(`"|S8"`, `{"id":"delta","dtype":">i8"}`),
		"int32 on big-endian strings":       v2(`">U1"`, `{"id":"delta","dtype":"<i4"}`),
	} {
		_, err := NewArray([]byte(doc), &mapChunks{}, nil)
		if err == nil || !strings.Contains(err.Error(), "does not support") {
			t.Errorf("%s: %v", name, err)
		}
	}
	// The same filters on real numbers still open.
	for name, doc := range map[string]string{
		"delta on int32":      v2(`"<i4"`, `{"id":"delta","dtype":"<i4"}`),
		"delta on datetime64": v2(`"<M8[s]"`, `{"id":"delta","dtype":"<M8[s]"}`),
		"astype on float64":   v2(`"<f8"`, `{"id":"astype","encode_dtype":"<f4","decode_dtype":"<f8"}`),
	} {
		if _, err := NewArray([]byte(doc), &mapChunks{}, nil); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// numcodecs takes a chunk's bytes as the filter's dtype, so with an integer
// dtype of the same size the filters work on data of any type. The chunks
// are those numcodecs 0.17.1 writes.
func TestIntegerFiltersOnOtherData(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct{ name, dtype, filters, data, chunk string }{
		{"complex64, delta", `"<c8"`, `{"id":"delta","dtype":"<i8","astype":"<i8"}`,
			"0000803f0000004000004040000080bf00000080000000c00000c07f00000080",
			"0000803f000000400000c0000000807f0000c03f000080000000c0ffffffffbf"},
		{"complex64, shuffle, delta", `"<c8"`, `{"id":"shuffle","elementsize":8},{"id":"delta","dtype":"<u8","astype":"<u8"}`,
			"0000803f0000004000004040000080bf00000080000000c00000c07f00000080",
			"0000000000000000804000c03f40807f80bfff3fc0bf7f800080000040bfc080"},
		{"fixed-length bytes, delta", `"|S4"`, `{"id":"delta","dtype":"<i4","astype":"<i4"}`,
			"6162000061626364fffe000000000000",
			"61620000000063649e9c9d9b0101ffff"},
		{"fixed-length bytes, astype", `"|S4"`, `{"id":"astype","encode_dtype":"<i8","decode_dtype":"<i4"}`,
			"6162000061626364fffe000000000000",
			"61620000000000006162636400000000fffe0000000000000000000000000000"},
		{"string, delta", `"<U1"`, `{"id":"delta","dtype":"<u4","astype":"<u4"}`,
			"61000000e9000000000000007a000000",
			"610000008800000017ffffff7a000000"},
		{"big-endian string, delta", `">U1"`, `{"id":"delta","dtype":">i4","astype":">i4"}`,
			"61000000e9000000000000007a000000",
			"0000006100000088ffffff170000007a"},
		{"raw bytes, delta", `"|V8"`, `{"id":"delta","dtype":"<i8","astype":"<i8"}`,
			"61626364656667680101010101010101ffffffffffffffff0000000000000000",
			"6162636465666768a09e9d9c9b9a9998fefefefefefefefe0100000000000000"},
		{"struct, delta", `[["a","<i4"],["b","<f4"]]`, `{"id":"delta","dtype":"<i8","astype":"<i8"}`,
			"010000000000204003000000000080bf00000000000000000700000000001041",
			"0100000000002040020000000000607ffdffffffffff7f400700000000001041"},
	} {
		t.Run(c.name, func(t *testing.T) {
			doc := `{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":` + c.dtype + `,"compressor":null,"fill_value":null,"order":"C","filters":[` + c.filters + `]}`
			a, err := NewArray([]byte(doc), &mapChunks{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			_, spec := a.chunkSpec([]uint64{0})
			chunk, err := hex.DecodeString(c.chunk)
			if err != nil {
				t.Fatal(err)
			}
			got, err := a.pipe.decode(ctx, chunk, spec)
			if err != nil {
				t.Fatal(err)
			}
			if h := hex.EncodeToString(got.Data); h != c.data {
				t.Errorf("read %s, want %s", h, c.data)
			}
			b, err := a.pipe.encode(ctx, got, spec)
			if err != nil {
				t.Fatal(err)
			}
			if h := hex.EncodeToString(b); h != c.chunk {
				t.Errorf("wrote %s, want %s", h, c.chunk)
			}
		})
	}
}

// Element sizes and datetime scales beyond NumPy's limits (2^31-1) are
// refused; a negative or huge size made parsing panic allocating the fill
// value.
func TestDataTypeSizesAreBounded(t *testing.T) {
	v3 := func(dt string) string {
		return `{"zarr_format":3,"node_type":"array","shape":[1],"data_type":` + dt + `,
			"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},
			"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"}]}`
	}
	v2 := func(dt string) string {
		return `{"zarr_format":2,"shape":[1],"chunks":[1],"dtype":` + dt + `,"fill_value":null,"order":"C","filters":null,"compressor":null}`
	}
	for _, doc := range []string{
		v3(`{"name":"raw_bytes","configuration":{"length_bytes":4611686018427387904}}`),
		v3(`{"name":"fixed_length_utf32","configuration":{"length_bytes":2147483648}}`),
		v3(`"r800000000000000000"`),
		v3(`{"name":"struct","configuration":{"fields":[{"name":"a","data_type":{"name":"raw_bytes","configuration":{"length_bytes":2147483647}}},
			{"name":"b","data_type":{"name":"raw_bytes","configuration":{"length_bytes":2147483647}}}]}}`),
		v3(`{"name":"numpy.timedelta64","configuration":{"unit":"h","scale_factor":4611686018427387904}}`),
		v3(`{"name":"numpy.datetime64","configuration":{"unit":"s","scale_factor":1.5}}`),
		v2(`"|S-5"`),
		v2(`"<U-1"`),
		v2(`"|V4611686018427387904"`),
		v2(`"<U1073741824"`),
		v2(`"<m8[4294967296s]"`),
		v2(`[["a", "|V2147483647"], ["b", "|V2147483647"]]`),
	} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panic: %v", doc, r)
				}
			}()
			if _, err := ParseMetadata([]byte(doc)); err == nil {
				t.Errorf("accepted %s", doc)
			}
		}()
	}
	// The same NumPy type strings in codec configurations.
	for _, dt := range []string{"<U-1", "|S-8", "<V2147483648"} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("astype %s: panic: %v", dt, r)
				}
			}()
			doc := []byte(`{"zarr_format":3,"node_type":"array","shape":[2],"data_type":"float32",
				"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"chunk_key_encoding":{"name":"default"},
				"fill_value":0,"codecs":[{"name":"numcodecs.astype","configuration":{"encode_dtype":"` + dt + `"}},{"name":"bytes"}]}`)
			if _, err := NewArray(doc, &mapChunks{}, nil); err == nil {
				t.Errorf("astype %s accepted", dt)
			}
		}()
	}
}

// ReadChunk turns panics into errors, as the other reads do.
func TestPanicInReadChunkIsAnError(t *testing.T) {
	doc := []byte(`{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"int8",
		"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},
		"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"}]}`)
	arr, err := NewArray(doc, panickySource{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := arr.ReadChunk(context.Background(), []uint64{1}); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Errorf("err = %v, want the panic as an error", err)
	}
}

// NDArrays whose data does not match their shape are errors, not panics.
func TestInconsistentNDArrays(t *testing.T) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{2, 2}, DataType: "int8"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	short := func(dt DataType) *NDArray { return &NDArray{Shape: []uint64{2, 2}, DataType: dt, Data: []byte{1}} }
	st := Struct(StructField{Name: "a", Type: MustDataType("int8")})
	for name, f := range map[string]func() error{
		"GetMask":  func() error { _, err := a.GetMask(ctx, short(MustDataType("bool"))); return err },
		"SetMask":  func() error { return a.SetMask(ctx, short(MustDataType("int8")), short(MustDataType("bool"))) },
		"Field":    func() error { _, err := short(st).Field("a"); return err },
		"Times":    func() error { _, err := short(Datetime64("s", 1)).Times(); return err },
		"Float64s": func() error { _, err := short(MustDataType("int8")).Float64s(); return err },
		"FillValue": func() error {
			_, err := (ArraySpec{Shape: []uint64{2}, DataType: "int16", FillValue: &NDArray{Shape: []uint64{}, DataType: MustDataType("int16"), Data: []byte{1}}}).Metadata()
			return err
		},
	} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panic: %v", name, r)
				}
			}()
			if err := f(); err == nil {
				t.Errorf("%s accepted inconsistent data", name)
			}
		}()
	}
}

// Concurrent calls on one array, each writing and reading back its own
// shards and reading the others', under the race detector.
func TestConcurrentUse(t *testing.T) {
	ctx := context.Background()
	for _, spec := range []ArraySpec{
		{Shape: []uint64{8, 30}, ChunkShape: []uint64{2, 3}, ShardShape: []uint64{4, 6}, DataType: "int32"},
		{Shape: []uint64{8, 30}, ChunkShape: []uint64{4, 6}, ShardShape: []uint64{8, 6}, DataType: "string",
			Codecs: []CodecSpec{Sharding([]uint64{2, 3}, []CodecSpec{VlenUTF8()}, nil, "start")}},
	} {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", spec, &CreateOptions{Options: Options{Concurrency: 8}})
		if err != nil {
			t.Fatal(err)
		}
		dt := a.DataType()
		const workers = 5 // one column of shards each
		done := make(chan error, workers)
		for w := range workers {
			go func() {
				lo := int64(6 * w)
				for i := range int64(20) {
					// Repeated indices: the last value wins.
					v := valuesND(dt, []uint64{3, 2}, []int64{i, i, i, i, i, i})
					if err := a.Set(ctx, v, Indices(1, 5, 5), Indices(lo+1, lo+1)); err != nil {
						done <- err
						return
					}
					if err := a.SetCoordinates(ctx, valuesND(dt, []uint64{2}, []int64{i, i}), []int64{0, 7}, []int64{lo, lo + 5}); err != nil {
						done <- err
						return
					}
					got, err := a.Get(ctx, Indices(0, 1, 5, 7, 5), Indices(lo, lo+1, lo+5, lo+1))
					if err != nil {
						done <- err
						return
					}
					// (Not ndValues: t.Fatal cannot be called here.)
					want := valuesND(dt, []uint64{}, []int64{i})
					for _, k := range []int{0, 5, 14, 19} {
						if dt.Variable() && got.Strings[k] != want.Strings[0] || !dt.Variable() && string(got.Data[4*k:4*k+4]) != string(want.Data) {
							done <- fmt.Errorf("element %d of %v %v after writing %d", k, got.Data, got.Strings, i)
							return
						}
					}
					// Shards other workers write to: a read concurrent with
					// a write to the same shard may fail.
					a.Get(ctx, SliceStep(0, End, 3), Indices(0, 29, 13, 13))
					a.GetCoordinates(ctx, []int64{0, 7, 3}, []int64{2, 29, 13})
				}
				done <- nil
			}()
		}
		for range workers {
			if err := <-done; err != nil {
				t.Fatal(err)
			}
		}
		for w := range int64(workers) {
			lo := 6 * w
			got, err := a.GetCoordinates(ctx, []int64{0, 7, 1, 5}, []int64{lo, lo + 5, lo + 1, lo + 1})
			if err != nil {
				t.Fatal(err)
			}
			if v := ndValues(t, got); !slices.Equal(v, []int64{19, 19, 19, 19}) {
				t.Errorf("%s: worker %d wrote %v", dt.Name, w, v)
			}
		}
	}
}

// numcodecs.shuffle with a huge elementsize from the metadata used to loop
// that many times over an empty buffer.
func TestShuffleOfEmptyBuffer(t *testing.T) {
	c, err := NewCodec(Codec("numcodecs.shuffle", map[string]any{"elementsize": math.MaxInt}), ChunkSpec{Shape: []uint64{1}, DataType: MustDataType("uint8")})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := c.(BytesCodec).Decode(nil); done <- err }()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("shuffling an empty buffer hangs")
	}
}

// A .zmetadata entry with only .zattrs is not a member: MemberNames
// listed it, and Members then failed to open it. (zarr-python refuses to
// open such a group at all.)
func TestConsolidatedV2OrphanAttributes(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	st.Set(ctx, ".zgroup", []byte(`{"zarr_format": 2}`))
	st.Set(ctx, ".zmetadata", []byte(`{"metadata": {".zgroup": {"zarr_format": 2}, "x/.zattrs": {"a": 1},
		"y/.zgroup": {"zarr_format": 2}}, "zarr_consolidated_format": 1}`))
	g, err := OpenGroup(ctx, st, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	names, err := g.MemberNames(ctx)
	if err != nil || !slices.Equal(names, []string{"y"}) {
		t.Errorf("MemberNames = %v, %v", names, err)
	}
	if _, err := g.Members(ctx); err != nil {
		t.Error(err)
	}
}

// emptyMissing returns empty, non-nil bytes for missing chunks.
type emptyMissing struct{ *mapChunks }

func (s emptyMissing) GetChunk(ctx context.Context, c []uint64, r ByteRange) ([]byte, bool, error) {
	b, ok, err := s.mapChunks.GetChunk(ctx, c, r)
	if !ok {
		b = []byte{}
	}
	return b, ok, err
}

// A partial write to a missing shard ignores whatever bytes the source
// returned with ok false.
func TestShardWriteToMissingShard(t *testing.T) {
	doc, err := ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, ShardShape: []uint64{4}, DataType: "int8"}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewArray(doc, emptyMissing{&mapChunks{}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	one, _ := FromSlice([]uint64{}, []int8{1})
	if err := a.Set(context.Background(), one, Index(1)); err != nil {
		t.Error(err)
	}
}

// TestNewGridChecks checks the chunk grids of new arrays against what
// zarr-python 3.4.2's create_array accepts (with array.rectilinear_chunks
// on). Stored metadata is read more leniently (see TestRepair): a chunk
// size of 0 there is read as 1, and rectilinear edges may overrun the
// array.
func TestNewGridChecks(t *testing.T) {
	u := func(v ...uint64) []uint64 { return v }
	e := func(v ...[]uint64) [][]uint64 { return v }
	empty := []uint64{} // not u(), which is nil
	cases := []struct {
		name string
		spec ArraySpec
		grid string // the compact chunk_grid (Zarr v3) or chunks (Zarr v2)
		err  string // or a part of the error
	}{
		// nil repeats the chunk size; zarr-python spells it as a number.
		{"nil", ArraySpec{Shape: u(4), ChunkShape: u(2), ChunkEdges: e(nil)}, `{"name":"regular","configuration":{"chunk_shape":[2]}}`, ""},
		{"nil beside edges", ArraySpec{Shape: u(4, 4), ChunkShape: u(2, 4), ChunkEdges: e(nil, u(2, 2))}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[2,[[2,2]]]}}`, ""},
		{"0-d", ArraySpec{Shape: u(), ChunkEdges: [][]uint64{}}, `{"name":"regular","configuration":{"chunk_shape":[]}}`, ""},
		{"too many dimensions", ArraySpec{Shape: u(4), ChunkEdges: e(nil, nil)}, "", "chunk edges for 2 dimensions"},
		// An empty list: "Chunk specification must not be empty".
		{"empty", ArraySpec{Shape: u(4), ChunkEdges: e(empty)}, "", "dimension 0 are empty"},
		{"empty, length 0", ArraySpec{Shape: u(0), ChunkEdges: e(empty)}, "", "dimension 0 are empty"},
		{"empty beside edges", ArraySpec{Shape: u(0, 4), ChunkEdges: e(empty, u(2, 2))}, "", "dimension 0 are empty"},
		{"empty beside nil", ArraySpec{Shape: u(4, 4), ChunkEdges: e(nil, empty)}, "", "dimension 1 are empty"},
		// Edges must sum to the length, but a zero-length dimension keeps
		// any edges: the chunks it grows into.
		{"short", ArraySpec{Shape: u(4, 4), ChunkEdges: e(u(2, 1), u(2, 2))}, "", "sum to 3"},
		{"long", ArraySpec{Shape: u(4, 4), ChunkEdges: e(u(2, 3), u(2, 2))}, "", "sum to 5"},
		{"length 0", ArraySpec{Shape: u(0), ChunkEdges: e(u(1))}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[[1]]}}`, ""},
		{"length 0, more edges", ArraySpec{Shape: u(0), ChunkEdges: e(u(2, 2))}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[[[2,2]]]}}`, ""},
		{"lengths 0", ArraySpec{Shape: u(0, 0), ChunkEdges: e(u(1), u(2))}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[[1],[2]]}}`, ""},
		{"length 0 nil beside edges", ArraySpec{Shape: u(0, 4), ChunkEdges: e(nil, u(2, 2))}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[1,[[2,2]]]}}`, ""},
		{"edges beside length 0 nil", ArraySpec{Shape: u(4, 0), ChunkEdges: e(u(4), nil)}, `{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[[4],1]}}`, ""},
		{"overflow", ArraySpec{Shape: u(1), ChunkEdges: e(u(math.MaxUint64, 2))}, "", "overflow"},
		// "All chunk sizes must be positive".
		{"edge 0", ArraySpec{Shape: u(4, 4), ChunkEdges: e(u(0, 4), u(2, 2))}, "", "edge 0"},
		{"edge 0, length 0", ArraySpec{Shape: u(0), ChunkEdges: e(u(0))}, "", "edge 0"},
		// "Chunk size must be positive or -1, got 0", in both formats.
		{"chunk 0", ArraySpec{Shape: u(4), ChunkShape: u(0)}, "", "size of 0"},
		{"chunk 0, length 0", ArraySpec{Shape: u(0), ChunkShape: u(0)}, "", "size of 0"},
		{"chunk 0 beside 2", ArraySpec{Shape: u(0, 4), ChunkShape: u(0, 2)}, "", "size of 0"},
		{"chunk 0 beside edges", ArraySpec{Shape: u(0, 4), ChunkShape: u(0, 2), ChunkEdges: e(nil, u(2, 2))}, "", "size of 0"},
		{"v2 chunk 0", ArraySpec{ZarrFormat: 2, Shape: u(4), ChunkShape: u(0)}, "", "size of 0"},
		{"v2 chunk 0, length 0", ArraySpec{ZarrFormat: 2, Shape: u(0), ChunkShape: u(0)}, "", "size of 0"},
		{"shard 0", ArraySpec{Shape: u(4), ChunkShape: u(1), ShardShape: u(0)}, "", "shard shape [0] has a size of 0"},
		{"shard 0, length 0", ArraySpec{Shape: u(0), ChunkShape: u(1), ShardShape: u(0)}, "", "shard shape [0] has a size of 0"},
		{"chunk 0 in a shard", ArraySpec{Shape: u(4), ChunkShape: u(0), ShardShape: u(4)}, "", "size of 0"},
		// A zero-length dimension gets chunks of 1 by default.
		{"default, length 0", ArraySpec{Shape: u(0, 4)}, `{"name":"regular","configuration":{"chunk_shape":[1,4]}}`, ""},
		{"v2 default, length 0", ArraySpec{ZarrFormat: 2, Shape: u(0, 4)}, `[1,4]`, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			c.spec.DataType = "int32"
			if c.spec.ZarrFormat == 2 {
				c.spec.DataType = "<i4"
			}
			var doc []byte
			var err error
			func() {
				defer func() {
					if p := recover(); p != nil {
						err = fmt.Errorf("panic: %v", p)
					}
				}()
				doc, err = c.spec.Metadata()
			}()
			if c.err != "" {
				if err == nil || !strings.Contains(err.Error(), c.err) {
					t.Fatalf("got %v, want an error with %q", err, c.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var d struct {
				ChunkGrid json.RawMessage `json:"chunk_grid"`
				Chunks    json.RawMessage `json:"chunks"`
			}
			if err := json.Unmarshal(doc, &d); err != nil {
				t.Fatal(err)
			}
			grid := d.ChunkGrid
			if c.spec.ZarrFormat == 2 {
				grid = d.Chunks
			}
			var b bytes.Buffer
			if err := json.Compact(&b, grid); err != nil {
				t.Fatal(err)
			}
			if b.String() != c.grid {
				t.Errorf("grid %s, want %s", b.String(), c.grid)
			}
		})
	}
}

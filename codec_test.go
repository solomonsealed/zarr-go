package zarr

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/klauspost/compress/zstd"
)

// xorCodec XORs every byte with key.
type xorCodec struct{ key byte }

func (c xorCodec) Encode(in []byte) ([]byte, error) {
	out := slices.Clone(in)
	for i := range out {
		out[i] ^= c.key
	}
	return out, nil
}

func (c xorCodec) Decode(in []byte) ([]byte, error) { return c.Encode(in) }

// xorElemSize is the element size the test.xor factory last received.
var xorElemSize atomic.Int64

func init() {
	RegisterBytesCodec("test.xor", func(cfg json.RawMessage, elemSize int) (BytesCodec, error) {
		xorElemSize.Store(int64(elemSize))
		var c struct{ Key *byte }
		if err := json.Unmarshal(cfg, &c); err != nil {
			return nil, err
		}
		if c.Key == nil {
			return nil, fmt.Errorf("no key")
		}
		return xorCodec{*c.Key}, nil
	})
	// A codec that can only decode.
	RegisterBytesCodec("test.unxor", func(json.RawMessage, int) (BytesCodec, error) {
		return BytesCodecFunc(xorCodec{0xff}.Decode), nil
	})
	RegisterCodec("test.wrong-kind", func(json.RawMessage, ChunkSpec) (any, error) { return 42, nil })
}

func TestRegisterBytesCodec(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	a, err := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{3}, DataType: "int16",
		Compressors: []CodecSpec{Codec("test.xor", map[string]any{"key": 0xff})}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := xorElemSize.Load(); got != 2 {
		t.Errorf("factory got element size %d, want 2", got)
	}
	data, _ := FromSlice([]uint64{3}, []int16{1, -2, 300})
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	stored, _, _ := st.Get(ctx, "a/c/0", ByteRange{})
	want := binary.LittleEndian.AppendUint16(nil, 1)
	want = binary.LittleEndian.AppendUint16(want, uint16(0xfffe))
	want = binary.LittleEndian.AppendUint16(want, 300)
	want, _ = xorCodec{0xff}.Encode(want)
	if !slices.Equal(stored, want) {
		t.Errorf("stored % x, want % x", stored, want)
	}
	b, err := OpenArray(ctx, st, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := b.ReadAll(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := got.Values(); !slices.Equal(v.([]int16), []int16{1, -2, 300}) {
		t.Errorf("read back %v", v)
	}

	// A decode-only codec reads, but refuses to write.
	u, err := CreateArray(ctx, st, "u", ArraySpec{Shape: []uint64{3}, DataType: "int16",
		Compressors: []CodecSpec{CodecJSON("test.unxor", "")}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	st.Set(ctx, "u/c/0", stored)
	if got, err := u.ReadAll(ctx); err != nil {
		t.Error(err)
	} else if v, _ := got.Values(); !slices.Equal(v.([]int16), []int16{1, -2, 300}) {
		t.Errorf("decode-only codec read %v", v)
	}
	if err := u.Set(ctx, data); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "test.unxor") {
		t.Errorf("writing through a decode-only codec: %v", err)
	}

	// Factory errors name the codec.
	_, err = CreateArray(ctx, st, "bad", ArraySpec{Shape: []uint64{3}, DataType: "int16",
		Compressors: []CodecSpec{Codec("test.xor", nil)}}, nil)
	if err == nil || !strings.Contains(err.Error(), `"test.xor"`) || !strings.Contains(err.Error(), "no key") {
		t.Errorf("missing key: %v", err)
	}
}

func TestNewCodecErrors(t *testing.T) {
	in := ChunkSpec{Shape: []uint64{2}, DataType: MustDataType("int16")}
	if _, err := NewCodec(CodecJSON("test.no-such-codec", ""), in); !errors.Is(err, ErrUnsupported) {
		t.Errorf("unknown codec: %v", err)
	}
	if _, err := NewCodec(CodecJSON("test.wrong-kind", ""), in); err == nil || !strings.Contains(err.Error(), "unknown kind") {
		t.Errorf("wrong kind: %v", err)
	}
	c, err := NewCodec(Codec("test.xor", map[string]any{"key": 1}), in)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := c.(BytesCodec); !ok {
		t.Errorf("test.xor is a %T", c)
	}
}

// TestLZMAExtremePreset: Python's lzma.PRESET_EXTREME is 2^31, beyond a
// 32-bit int, and such arrays must still open on 32-bit platforms.
func TestLZMAExtremePreset(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	// As numcodecs writes LZMA(preset=9 | lzma.PRESET_EXTREME).
	st.Set(ctx, "a/.zarray", []byte(`{"zarr_format": 2, "shape": [3], "chunks": [3], "dtype": "<i2",
		"compressor": {"id": "lzma", "format": 1, "check": -1, "preset": 2147483657, "filters": null},
		"fill_value": 0, "order": "C", "filters": null}`))
	a, err := OpenArray(ctx, st, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := FromSlice([]uint64{3}, []int16{1, -2, 300})
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	got, err := a.ReadAll(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := got.Values(); !slices.Equal(v.([]int16), []int16{1, -2, 300}) {
		t.Errorf("read back %v", v)
	}
}

func TestCodecSpecJSON(t *testing.T) {
	for _, tc := range []struct {
		spec CodecSpec
		want string
	}{
		{Codec("zstd", map[string]any{"level": 1, "checksum": false}), `{"name":"zstd","configuration":{"checksum":false,"level":1}}`},
		{Codec("crc32c", nil), `{"name":"crc32c","configuration":{}}`},
		{CodecJSON("crc32c", ""), `{"name":"crc32c"}`},
		{CodecJSON("x", `{"b": 1, "a": [1, 2]}`), `{"name":"x","configuration":{"b":1,"a":[1,2]}}`},
	} {
		b, err := json.Marshal(tc.spec)
		if err != nil || string(b) != tc.want {
			t.Errorf("Marshal(%v) = %s, %v; want %s", tc.spec, b, err, tc.want)
			continue
		}
		var back CodecSpec
		if err := json.Unmarshal(b, &back); err != nil {
			t.Fatal(err)
		}
		if again, _ := json.Marshal(back); string(again) != tc.want {
			t.Errorf("round trip of %s gave %s", tc.want, again)
		}
	}
	var bare CodecSpec
	if err := json.Unmarshal([]byte(`"bytes"`), &bare); err != nil || bare.Name != "bytes" || bare.Configuration != nil {
		t.Errorf("bare name: %+v, %v", bare, err)
	}
	if err := json.Unmarshal([]byte(`3`), &bare); err == nil {
		t.Error("a number parsed as a codec")
	}
}

// compressorInputs are buffers to compress: empty, one byte, 64 KiB of
// byte(i/5), and a smooth n × n float32 field.
func compressorInputs(n int) map[string][]byte {
	seq := make([]byte, 64<<10)
	for i := range seq {
		seq[i] = byte(i / 5)
	}
	field := make([]byte, 0, 4*n*n)
	for i := range n * n {
		y, x := float64(i/n), float64(i%n)
		v := 500 + 120*math.Sin(x/90)*math.Cos(y/130) + float64(i*7919%13)/16
		field = binary.LittleEndian.AppendUint32(field, math.Float32bits(float32(v)))
	}
	return map[string][]byte{"empty": {}, "1B": {7}, "64KiB": seq, "field": field}
}

// The gzip, zlib and zstd codecs reuse writers and encoders. Their output must
// not depend on what was encoded before, belong to the caller, and be the same
// when several goroutines encode at once. For zstd, and for gzip and zlib above
// level 6, it is that of a plain encoder or writer.
func TestCompressorReuse(t *testing.T) {
	inputs := compressorInputs(256)
	type compressor struct {
		spec CodecSpec
		// fresh compresses with a new writer or encoder, as every encode
		// did before.
		fresh func([]byte) []byte
	}
	deflate := func(w io.WriteCloser, buf *bytes.Buffer, in []byte) []byte {
		w.Write(in)
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		return buf.Bytes()
	}
	unpooled := func(level int, in []byte, compress func([]byte, int) ([]byte, error)) []byte {
		clear(gzipWriters[:])
		clear(zlibWriters[:])
		clear(huffmanWriters[:])
		out, err := compress(in, level)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	var cases []compressor
	for level := range 10 {
		cases = append(cases, compressor{Codec("gzip", map[string]any{"level": level}), func(in []byte) []byte {
			if level >= 1 && level <= 6 {
				return unpooled(level, in, gzipBytes)
			}
			var buf bytes.Buffer
			w, _ := gzip.NewWriterLevel(&buf, level)
			return deflate(w, &buf, in)
		}})
	}
	cases = append(cases, compressor{Codec("numcodecs.gzip", nil), func(in []byte) []byte {
		return unpooled(1, in, gzipBytes)
	}})
	for _, level := range []int{-3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12} {
		cases = append(cases, compressor{Codec("numcodecs.zlib", map[string]any{"level": level}), func(in []byte) []byte {
			if level != 0 && level <= 6 {
				return unpooled(level, in, zlibBytes)
			}
			var buf bytes.Buffer
			w, _ := zlib.NewWriterLevel(&buf, min(level, 9))
			return deflate(w, &buf, in)
		}})
	}
	for _, level := range []int{-5, -1, 0, 1, 2, 5, 6, 19} {
		for _, checksum := range []bool{false, true} {
			lvl := level
			if lvl == 0 {
				lvl = 3
			}
			enc, err := zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.EncoderLevelFromZstd(max(lvl, 1))),
				zstd.WithEncoderCRC(checksum), zstd.WithEncoderConcurrency(1), zstd.WithZeroFrames(true), zstd.WithAllLitEntropyCompression(true))
			if err != nil {
				t.Fatal(err)
			}
			cases = append(cases, compressor{Codec("zstd", map[string]any{"level": level, "checksum": checksum}), func(in []byte) []byte {
				return enc.EncodeAll(in, nil)
			}})
		}
	}
	in := ChunkSpec{Shape: []uint64{1}, DataType: MustDataType("uint8")}
	for _, cc := range cases {
		cfg, _ := json.Marshal(cc.spec)
		c, err := NewCodec(cc.spec, in)
		if err != nil {
			t.Fatal(err)
		}
		codec := c.(BytesToBytesCodec)
		want := map[string][]byte{}
		for name, b := range inputs {
			want[name] = cc.fresh(b)
		}
		// Every encode's output is checked after all of them, so that
		// output sharing a pooled buffer would have been overwritten.
		const workers, rounds = 4, 2
		got := make([][]map[string][]byte, workers)
		var wg sync.WaitGroup
		for w := range workers {
			wg.Go(func() {
				for range rounds {
					out := map[string][]byte{}
					for name, b := range inputs {
						var err error
						if out[name], err = codec.Encode(b); err != nil {
							t.Error(err)
						}
					}
					got[w] = append(got[w], out)
				}
			})
		}
		wg.Wait()
		for _, outs := range got {
			for _, out := range outs {
				for name, b := range out {
					if !bytes.Equal(b, want[name]) {
						t.Fatalf("%s, %s: %d bytes differ from a new writer's %d", cfg, name, len(b), len(want[name]))
					}
				}
			}
		}
		for name, b := range want {
			if back, err := codec.Decode(b); err != nil || !bytes.Equal(back, inputs[name]) {
				t.Fatalf("%s, %s: round trip: %v", cfg, name, err)
			}
		}
	}

	// A reused deflate writer allocates little more than its output; a new
	// one allocates about 1 MB. The least of several encodes is compared,
	// since the race detector makes sync.Pool drop some writers.
	for _, spec := range []CodecSpec{Codec("gzip", map[string]any{"level": 5}), Codec("numcodecs.zlib", nil)} {
		c, _ := NewCodec(spec, in)
		least := uint64(math.MaxUint64)
		for range 10 {
			least = min(least, allocated(func() { c.(BytesEncoder).Encode(inputs["64KiB"]) }))
		}
		if least > 64<<10 {
			t.Errorf("%s allocated %d bytes per encode", spec.Name, least)
		}
	}
	// zstd levels that map to one encoder level share its encoder: after a
	// level-19 encode, which makes a 50 MB encoder, the other levels from
	// 10 up allocate little more than their output.
	// Here too the least of several counts.
	z := inputs["64KiB"]
	for _, level := range []int{10, 15, 22} {
		least := uint64(math.MaxUint64)
		for range 10 {
			zstdBytes(z, 19, false)
			least = min(least, allocated(func() { zstdBytes(z, level, false) }))
		}
		if least > 1<<20 {
			t.Errorf("zstd level %d allocated %d bytes", level, least)
		}
	}
}

func BenchmarkCompressors(b *testing.B) {
	inputs := compressorInputs(1000)
	in := ChunkSpec{Shape: []uint64{1}, DataType: MustDataType("uint8")}
	for _, spec := range []CodecSpec{
		Codec("gzip", map[string]any{"level": 5}),
		Codec("numcodecs.gzip", nil),
		Codec("numcodecs.zlib", nil),
		Codec("zstd", map[string]any{"level": 0}),
	} {
		c, err := NewCodec(spec, in)
		if err != nil {
			b.Fatal(err)
		}
		for _, name := range []string{"64KiB", "field"} {
			data := inputs[name]
			if name == "field" {
				name = "1000x1000f32"
			}
			b.Run(spec.Name+"/"+name, func(b *testing.B) {
				b.SetBytes(int64(len(data)))
				b.ReportAllocs()
				for b.Loop() {
					if _, err := c.(BytesEncoder).Encode(data); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// A Zarr v2 array filter after a bytes filter works on the bytes as
// numcodecs leaves them (#85): Delta views Shuffle's output as its dtype.
// The chunks are those zarr-python 3.4.1 with numcodecs 0.17.1 writes for
// the same arrays (consistency/testdata/v2-filter-order holds the first).
func TestV2BytesFilterBeforeArrayFilter(t *testing.T) {
	ctx := context.Background()
	shuffle := func(n int) string { return fmt.Sprintf(`{"id":"shuffle","elementsize":%d}`, n) }
	for _, c := range []struct {
		name, dtype, filters string
		values               []float64 // written
		read                 []float64 // read back (lossy filters)
		chunks               [2]string // in hex
	}{
		{"shuffle-delta", `"<i4"`, shuffle(4) + `,{"id":"delta","dtype":"<i4","astype":"<i4"}`,
			[]float64{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000}, nil,
			[2]string{"00e8d0b8001b365200fdf8f400000000", "a08870586f8aa6c2f1ece8e400000000"}},
		{"big-endian", `">i4"`, shuffle(4) + `,{"id":"delta","dtype":">i4","astype":">i4"}`,
			[]float64{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000}, nil,
			[2]string{"00000000000000000003070b00e5c9ad", "00000000000000000f13171b9175593d"}},
		{"shuffle-delta-shuffle", `"<i4"`, shuffle(4) + `,{"id":"delta","dtype":"<i4","astype":"<i4"},` + shuffle(4),
			[]float64{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000}, nil,
			[2]string{"00000000e81bfd00d036f800b852f400", "a06ff100888aec0070a6e80058c2e400"}},
		// FixedScaleOffset rounds the shuffled bytes taken as float64s.
		{"shuffle-astype-fixedscaleoffset", `"<f8"`, shuffle(8) + `,{"id":"astype","encode_dtype":"<f8","decode_dtype":"<f8"},{"id":"fixedscaleoffset","scale":1,"offset":0,"dtype":"<f8","astype":"<f8"}`,
			[]float64{0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5}, []float64{0, 0, 0, 0, 0, math.Copysign(0, -1), 2, 2},
			[2]string{strings.Repeat("00", 32), strings.Repeat("00", 29) + "804040"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			doc := `{"shape":[8],"chunks":[4],"dtype":` + c.dtype + `,"fill_value":0,"order":"C","filters":[` + c.filters + `],"dimension_separator":".","compressor":null,"zarr_format":2}`
			// Writing gives zarr-python's chunks.
			store := NewMemoryStore()
			must(t, store.Set(ctx, "a/.zarray", []byte(doc)))
			a, err := OpenArray(ctx, store, "a", nil)
			if err != nil {
				t.Fatal(err)
			}
			data, err := FromValues([]uint64{8}, a.DataType(), c.values)
			if err != nil {
				t.Fatal(err)
			}
			must(t, a.Write(ctx, []uint64{0}, data))
			for i, want := range c.chunks {
				got, _, _ := store.Get(ctx, fmt.Sprintf("a/%d", i), ByteRange{})
				if hex.EncodeToString(got) != want {
					t.Errorf("chunk %d: %x, want %s", i, got, want)
				}
			}
			// Reading zarr-python's chunks gives its values.
			py := NewMemoryStore()
			must(t, py.Set(ctx, "a/.zarray", []byte(doc)))
			for i, h := range c.chunks {
				b, _ := hex.DecodeString(h)
				must(t, py.Set(ctx, fmt.Sprintf("a/%d", i), b))
			}
			pa, err := OpenArray(ctx, py, "a", nil)
			if err != nil {
				t.Fatal(err)
			}
			read := c.read
			if read == nil {
				read = c.values
			}
			got, err := pa.ReadAll(ctx)
			if err != nil {
				t.Fatal(err)
			}
			vals, _ := got.Values()
			if fmt.Sprint(vals) != fmt.Sprint(read) {
				t.Errorf("read %v, want %v", vals, read)
			}
		})
	}
}

// Array filters after the array-to-bytes codec stay refused in Zarr v3,
// and in Zarr v2 for filters that change the number of elements.
func TestArrayFilterAfterBytesRefused(t *testing.T) {
	ctx := context.Background()
	for name, doc := range map[string]string{
		"v3 transpose after bytes":  `{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"},{"name":"transpose","configuration":{"order":[1,0]}}]}`,
		"v2 packbits after shuffle": `{"zarr_format":2,"shape":[8],"chunks":[8],"dtype":"|b1","fill_value":false,"order":"C","filters":[{"id":"shuffle","elementsize":1},{"id":"packbits"}],"compressor":null}`,
	} {
		store := NewMemoryStore()
		key := "a/zarr.json"
		if strings.Contains(doc, `"zarr_format":2`) {
			key = "a/.zarray"
		}
		must(t, store.Set(ctx, key, []byte(doc)))
		if _, err := OpenArray(ctx, store, "a", nil); err == nil {
			t.Errorf("%s: opened", name)
		} else {
			t.Logf("%s: %v", name, err)
		}
	}
}

// A codec that has 31 or 32 bits for a size refuses one that does not fit.
// numcodecs.lz4 used to encode such a chunk as its header alone, and the vlen
// codecs stored the lower 32 bits of an item's length. Nothing touches the
// buffers, so they take address space and hardly any memory.
func TestSizesCodecsCannotHold(t *testing.T) {
	if math.MaxInt == math.MaxInt32 {
		t.Skip("needs 64 bits")
	}
	t.Cleanup(runtime.GC) // or the next tests could leave 4 GB of garbage
	size := uint64(1) << 32
	buf := make([]byte, size)
	for _, c := range []struct {
		codec, dataType string
		size            uint64
		err             string
	}{
		{"numcodecs.lz4", "uint8", 0x7E000000 + 1, "zarr: lz4: chunk of 2113929217 bytes exceeds the limit of 2113929216"},
		{"numcodecs.blosc", "uint8", 1<<31 - 16, "blosc: input of 2147483632 bytes exceeds 2147483631"},
		{"vlen-bytes", "variable_length_bytes", size, "zarr: vlen item of 4294967296 bytes exceeds the limit of 4294967295"},
		{"vlen-utf8", "string", size, "zarr: vlen item of 4294967296 bytes exceeds the limit of 4294967295"},
	} {
		spec := ChunkSpec{Shape: []uint64{c.size}, DataType: MustDataType(c.dataType)}
		codec, err := NewCodec(Codec(c.codec, nil), spec)
		if err != nil {
			t.Fatal(err)
		}
		var enc []byte
		if spec.DataType.Variable() {
			items := []string{"a", unsafe.String(&buf[0], c.size)}
			spec.Shape = []uint64{2}
			enc, err = codec.(ArrayToBytesCodec).Encode(t.Context(), &NDArray{Shape: spec.Shape, DataType: spec.DataType, Strings: items}, spec)
		} else {
			enc, err = codec.(BytesToBytesCodec).Encode(buf[:c.size])
		}
		if err == nil || err.Error() != c.err {
			t.Errorf("%s: %d bytes and error %v, want error %s", c.codec, len(enc), err, c.err)
		}
	}
}

// A numcodecs filter computes on the chunk's bytes taken as its dtype,
// whatever the array's (#94): Delta with dtype "<i4" on float32 data
// differences the bit patterns, which loses nothing. The chunks are those
// zarr-python 3.4.1 with numcodecs 0.17.1 writes for the same arrays
// (consistency/testdata/v2-filter-dtype holds the first).
func TestFilterDTypeOfAnotherKind(t *testing.T) {
	ctx := context.Background()
	const one, two = `"shape":[4],"chunks":[4],"order":"C"`, `"shape":[8],"chunks":[4],"order":"C"`
	v2 := func(layout, dtype, filters string) string {
		return `{` + layout + `,"dtype":` + dtype + `,"fill_value":null,"filters":[` + filters + `],"dimension_separator":".","compressor":null,"zarr_format":2}`
	}
	v3 := func(dataType, filters string) string {
		return `{"zarr_format":3,"node_type":"array","shape":[8],"data_type":"` + dataType + `","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},` +
			`"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[` + filters + `,{"name":"bytes","configuration":{"endian":"little"}}]}`
	}
	nan := float32(math.NaN())
	floats := []float32{1, 2, 1.5, 2.25, float32(math.Copysign(0, -1)), nan, float32(math.Inf(1)), math.Float32frombits(1)}
	for _, c := range []struct {
		name, doc string
		values    any
		chunks    map[string]string // in hex, by key
	}{
		{"delta-int-on-float", v2(two, `"<f4"`, `{"id":"delta","dtype":"<i4","astype":"<i4"}`), floats,
			map[string]string{"0": "0000803f000080000000c0ff00005000", "1": "000000800000c0ff0000c0ff01008080"}},
		{"big-endian", v2(two, `">f4"`, `{"id":"delta","dtype":">i4","astype":">i4"}`), floats,
			map[string]string{"0": "3f80000000800000ffc0000000500000", "1": "80000000ffc00000ffc0000080800001"}},
		{"fortran-order", v2(`"shape":[2,4],"chunks":[2,4],"order":"F"`, `"<f4"`, `{"id":"delta","dtype":"<i4","astype":"<i4"}`), floats,
			map[string]string{"0.0": "0000803f00008040000000c00000c03f000000c00000c03f000090c00100f0bf"}},
		// zarr-python writes the same chunks through its Zarr v3 codec, and
		// then reads the bit patterns back as values (1065353216 for 1).
		{"v3-delta-int-on-float", v3("float32", `{"name":"numcodecs.delta","configuration":{"dtype":"<i4"}}`), floats,
			map[string]string{"c/0": "0000803f000080000000c0ff00005000", "c/1": "000000800000c0ff0000c0ff01008080"}},
		{"delta-int-on-float64", v2(one, `"<f8"`, `{"id":"delta","dtype":"<i8","astype":"<i8"}`), []float64{0.1, 0.2, 0.30000000000000004, -1e300},
			map[string]string{"0": "9a9999999999b93f00000000000010009a999999999909006842cd5409b164be"}},
		// The first element is the uint32 4294967295, not -1.
		{"delta-uint-on-int-wider", v2(one, `"<i4"`, `{"id":"delta","dtype":"<u4","astype":"<i8"}`), []int32{-1, 2, math.MinInt32, 7},
			map[string]string{"0": "ffffffff000000000300000000000000feffff7f000000000700008000000000"}},
		{"delta-int-on-bool", v2(one, `"|b1"`, `{"id":"delta","dtype":"|i1","astype":"|i1"}`), []bool{true, false, true, true},
			map[string]string{"0": "01ff0100"}},
		// 65535, 5, 32768 and 100 as float32.
		{"fixedscaleoffset-uint-on-int", v2(one, `"<i2"`, `{"id":"fixedscaleoffset","scale":1,"offset":0,"dtype":"<u2","astype":"<f4"}`), []int16{-1, 5, math.MinInt16, 100},
			map[string]string{"0": "00ff7f470000a040000000470000c842"}},
		// The bit patterns as int64, sign-extended.
		{"astype-int-on-float", v2(one, `"<f4"`, `{"id":"astype","encode_dtype":"<i8","decode_dtype":"<i4"}`), []float32{1.5, -2, nan, 0.5},
			map[string]string{"0": "0000c03f00000000000000c0ffffffff0000c07f000000000000003f00000000"}},
		// After another filter, the dtype is compared with that filter's
		// output: bytes taken as float32, and the int32s -1, 2, 1000, -30.
		{"shuffle-delta", v2(one, `"<f4"`, `{"id":"shuffle","elementsize":4},{"id":"delta","dtype":"<i4","astype":"<i4"}`), []float32{1.5, -2, nan, 0.5},
			map[string]string{"0": "0000000000000000c000c0007fbfbf3e"}},
		{"fixedscaleoffset-delta", v2(one, `"<f8"`, `{"id":"fixedscaleoffset","scale":10,"offset":0,"dtype":"<f8","astype":"<i4"},{"id":"delta","dtype":"<u4","astype":"<i8"}`), []float64{-0.1, 0.2, 100, -3},
			map[string]string{"0": "ffffffff000000000300000000000000e603000000000000fafbffff00000000"}},
		// Integers, datetimes and timedeltas of one size hold the same bits.
		{"delta-uint-on-int", v2(one, `"<i4"`, `{"id":"delta","dtype":"<u4","astype":"<u4"}`), []int32{-1, 2, math.MinInt32, 7},
			map[string]string{"0": "ffffffff03000000feffff7f07000080"}},
		{"delta-int-on-datetime", v2(one, `"<M8[s]"`, `{"id":"delta","dtype":"<i8","astype":"<i8"}`), []int64{0, 1000, -5, 86400},
			map[string]string{"0": "0000000000000000e80300000000000013fcffffffffffff8551010000000000"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			meta := "a/.zarray"
			if strings.Contains(c.doc, `"zarr_format":3`) {
				meta = "a/zarr.json"
			}
			// Writing gives zarr-python's chunks.
			store := NewMemoryStore()
			must(t, store.Set(ctx, meta, []byte(c.doc)))
			a, err := OpenArray(ctx, store, "a", nil)
			if err != nil {
				t.Fatal(err)
			}
			data, err := FromValues(a.Shape(), a.DataType(), c.values)
			if err != nil {
				t.Fatal(err)
			}
			must(t, a.Set(ctx, data))
			for key, want := range c.chunks {
				got, _, _ := store.Get(ctx, "a/"+key, ByteRange{})
				if hex.EncodeToString(got) != want {
					t.Errorf("chunk %s: %x, want %s", key, got, want)
				}
			}
			// Reading zarr-python's chunks gives the values, bit for bit.
			py := NewMemoryStore()
			must(t, py.Set(ctx, meta, []byte(c.doc)))
			for key, h := range c.chunks {
				b, _ := hex.DecodeString(h)
				must(t, py.Set(ctx, "a/"+key, b))
			}
			pa, err := OpenArray(ctx, py, "a", nil)
			if err != nil {
				t.Fatal(err)
			}
			got, err := pa.ReadAll(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if !got.DataType.Equal(a.DataType()) || !bytes.Equal(got.Data, data.Data) {
				t.Errorf("read %s % x, want % x", got.DataType, got.Data, data.Data)
			}
		})
	}

	// A dtype of another kind that is not an integer type is refused.
	// numcodecs loses data through a float or bool dtype (Delta with "<f4"
	// reads the int32s -5000000, 2, 3, 4 back as -5000000 and three times
	// -805696), computes on pairs of float32 for "<c8", and fails on "|S4".
	for name, doc := range map[string]string{
		"delta float on int":            v2(one, `"<i4"`, `{"id":"delta","dtype":"<f4"}`),
		"delta bool on uint":            v2(one, `"|u1"`, `{"id":"delta","dtype":"|b1"}`),
		"delta complex on float":        v2(one, `"<f8"`, `{"id":"delta","dtype":"<c8","astype":"<f8"}`),
		"delta bytes on int":            v2(one, `"<i4"`, `{"id":"delta","dtype":"|S4","astype":"<i4"}`),
		"fixedscaleoffset float on int": v2(one, `"<i8"`, `{"id":"fixedscaleoffset","scale":1,"offset":0,"dtype":"<f8","astype":"<i4"}`),
		"astype float on int":           v2(one, `"<i4"`, `{"id":"astype","encode_dtype":"<i2","decode_dtype":"<f4"}`),
		"quantize on int":               v2(one, `"<i4"`, `{"id":"quantize","digits":1,"dtype":"<f4"}`),
		"v3 delta float on int":         v3("int32", `{"name":"numcodecs.delta","configuration":{"dtype":"<f4"}}`),
	} {
		_, err := NewArray([]byte(doc), &mapChunks{}, nil)
		if err == nil || !strings.Contains(err.Error(), "does not match") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

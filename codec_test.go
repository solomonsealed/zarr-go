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
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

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

// The gzip, zlib and zstd codecs reuse writers and encoders. Their output
// must be the same as a new writer's, as before, belong to the caller, and
// be the same when several goroutines encode at once.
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
	var cases []compressor
	for level := range 10 {
		cases = append(cases, compressor{Codec("gzip", map[string]any{"level": level}), func(in []byte) []byte {
			var buf bytes.Buffer
			w, _ := gzip.NewWriterLevel(&buf, level)
			return deflate(w, &buf, in)
		}})
	}
	cases = append(cases, compressor{Codec("numcodecs.gzip", nil), func(in []byte) []byte {
		var buf bytes.Buffer
		w, _ := gzip.NewWriterLevel(&buf, 1)
		return deflate(w, &buf, in)
	}})
	for _, level := range []int{-3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12} {
		cases = append(cases, compressor{Codec("numcodecs.zlib", map[string]any{"level": level}), func(in []byte) []byte {
			var buf bytes.Buffer
			w, _ := zlib.NewWriterLevel(&buf, min(max(level, -1), 9))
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
				zstd.WithEncoderCRC(checksum), zstd.WithEncoderConcurrency(1), zstd.WithZeroFrames(true))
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
	z := inputs["64KiB"]
	zstdBytes(z, 19, false)
	for _, level := range []int{10, 15, 22} {
		if n := allocated(func() { zstdBytes(z, level, false) }); n > 1<<20 {
			t.Errorf("zstd level %d allocated %d bytes", level, n)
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

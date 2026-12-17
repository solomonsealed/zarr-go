package zarr

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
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

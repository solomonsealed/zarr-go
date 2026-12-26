package zarr

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// The decoder itself must reject excess output, before the bytes
// serializer checks whether a fixed-size chunk has the correct length.
func TestBoundedDecompressors(t *testing.T) {
	data := bytes.Repeat([]byte("rain"), 1024)
	for _, codec := range []CodecSpec{Zstd(1), Codec("numcodecs.zstd", nil), Blosc("lz4", 5, "noshuffle"), Codec("numcodecs.blosc", nil), Codec("numcodecs.lz4", nil), Codec("numcodecs.lzma", nil)} {
		t.Run(codec.Name, func(t *testing.T) {
			doc, err := ArraySpec{Shape: []uint64{uint64(len(data))}, DataType: "uint8", Compressors: []CodecSpec{codec}}.Metadata()
			if err != nil {
				t.Fatal(err)
			}
			a, err := NewArray(doc, &fuzzChunks{}, nil)
			if err != nil {
				t.Fatal(err)
			}
			c := a.pipe.bb[0]
			in, err := c.(BytesEncoder).Encode(data)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := decodeAtMost(c, in, len(data)-1); err == nil {
				t.Error("accepted one byte too many")
			}
			out, err := decodeAtMost(c, in, len(data))
			if err != nil || !bytes.Equal(out, data) {
				t.Fatalf("at limit: %d bytes, %v", len(out), err)
			}
		})
	}
}

func TestZstdLimitAcrossFrames(t *testing.T) {
	data := bytes.Repeat([]byte("a"), 70000)
	frame, err := zstdBytes(data, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	in := bytes.Repeat(frame, 2)
	if _, err := unzstdAtMost(in, 2*len(data)-1); err == nil {
		t.Error("allowed a second frame past the limit")
	}
	out, err := unzstdAtMost(in, 2*len(data))
	if err != nil || !bytes.Equal(out, bytes.Repeat(data, 2)) {
		t.Fatalf("at limit: %d bytes, %v", len(out), err)
	}
}

// A streaming encoder can omit the frame content size. The reader must
// still accept a valid payload spanning several blocks and stop at the
// chunk boundary even though there is no header size to check.
func TestZstdLimitWithoutContentSize(t *testing.T) {
	data := bytes.Repeat([]byte("snow"), 275000)
	var in bytes.Buffer
	w, err := zstd.NewWriter(&in, zstd.WithEncoderConcurrency(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	var h zstd.Header
	if err := h.Decode(in.Bytes()); err != nil || h.HasFCS {
		t.Fatalf("expected streaming frame: %v, %v", h, err)
	}
	if n, err := zstdCapacity(in.Bytes(), math.MaxInt32); err != nil || n > 1<<20 {
		t.Fatalf("initial reservation %d bytes, %v", n, err)
	}
	if _, err := unzstdAtMost(in.Bytes(), len(data)-1); err == nil {
		t.Error("accepted too much output")
	}
	got, err := unzstdAtMost(in.Bytes(), len(data))
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("at limit: %d bytes, %v", len(got), err)
	}
}

func TestZstdBlockBounds(t *testing.T) {
	// No declared size, 1 KiB window, then a final RLE block of
	// 1025 bytes or a reserved block type. Only inspect the headers.
	for _, block := range [][]byte{{11, 32, 0, 0}, {7, 0, 0}} {
		frame := append([]byte{0x28, 0xb5, 0x2f, 0xfd, 0, 0}, block...)
		if _, err := zstdCapacity(frame, math.MaxInt); err == nil {
			t.Fatalf("accepted invalid block %x", block)
		}
	}
	// A caller's generous limit cannot raise the decoder's 16 GiB ceiling.
	frame := []byte{0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0}
	if _, err := zstdCapacity(frame, math.MaxInt); err == nil {
		t.Fatal("accepted frame beyond decoder ceiling")
	}
}

func TestMaxVlenChunkBytes(t *testing.T) {
	ctx := t.Context()
	shape := []uint64{2}
	for _, c := range []struct {
		name  string
		spec  ArraySpec
		limit int
	}{
		{"uncompressed", ArraySpec{DataType: "string", Compressors: []CodecSpec{}}, 18},
		{"gzip", ArraySpec{DataType: "string", Compressors: []CodecSpec{Gzip(1)}}, 18},
		{"v2", ArraySpec{ZarrFormat: 2, DataType: "string", Compressors: []CodecSpec{Codec("zlib", nil)}}, 18},
		{"sharded", ArraySpec{DataType: "variable_length_bytes", ChunkShape: []uint64{1}, ShardShape: shape}, 11},
	} {
		t.Run(c.name, func(t *testing.T) {
			c.spec.Shape = shape
			s := NewMemoryStore()
			a, err := CreateArray(ctx, s, "a", c.spec, nil)
			if err != nil {
				t.Fatal(err)
			}
			// Two entries of three bytes each. The count and lengths
			// take another twelve bytes, or eight per one-entry chunk.
			values := []string{"red", "sky"}
			want, err := FromValues(shape, a.DataType(), values)
			if err != nil {
				t.Fatal(err)
			}
			if err := a.Set(ctx, want); err != nil {
				t.Fatal(err)
			}
			for _, limit := range []int{0, c.limit, c.limit - 1} {
				r, err := OpenArray(ctx, s, "a", &Options{MaxVlenChunkBytes: limit})
				if err != nil {
					t.Fatal(err)
				}
				got, err := r.Get(ctx)
				if limit == c.limit-1 {
					if err == nil {
						t.Error("accepted oversized vlen chunk")
					}
					if _, err := r.ReadChunk(ctx, []uint64{0}); err == nil {
						t.Error("ReadChunk accepted oversized vlen chunk")
					}
				} else if err != nil || !slices.Equal(got.Strings, values) {
					t.Fatalf("limit %d: got %v, %v", limit, got, err)
				}
			}
		})
	}
}

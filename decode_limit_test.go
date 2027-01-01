package zarr

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math"
	"math/rand/v2"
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
			if _, err := decodeAtMost(c, in, len(data)-1); !errors.Is(err, ErrChunkTooLarge) {
				t.Errorf("one byte too many: %v, want ErrChunkTooLarge", err)
			}
			out, err := decodeAtMost(c, in, len(data))
			if err != nil || !bytes.Equal(out, data) {
				t.Fatalf("at limit: %d bytes, %v", len(out), err)
			}
		})
	}
}

// Decoding a gzip or zlib chunk allocates little more than the chunk. If it is
// far smaller than the limit, that is still twice its size at most (#145).
func TestInflateAllocations(t *testing.T) {
	for _, data := range [][]byte{compressorInputs(512)["field"], make([]byte, 1<<20)} {
		for _, c := range []struct {
			name   string
			encode func(in []byte, level int) ([]byte, error)
			decode func(in []byte, max int) ([]byte, error)
		}{{"gzip", gzipBytes, gunzip}, {"zlib", zlibBytes, unzlib}} {
			in, err := c.encode(data, 6)
			if err != nil {
				t.Fatal(err)
			}
			for _, max := range []int{len(data), 1 << 30, -1} {
				var out []byte
				n := allocated(func() { out, err = c.decode(in, max) })
				if err != nil || !bytes.Equal(out, data) {
					t.Fatalf("%s, at most %d bytes: %d bytes, %v", c.name, max, len(out), err)
				}
				most := uint64(2 * len(data))
				if max == len(data) {
					most = uint64(len(data) * 3 / 2)
				}
				if n > most {
					t.Errorf("%s, at most %d bytes: allocated %d bytes to decode %d to %d", c.name, max, n, len(in), len(data))
				}
			}
		}
	}
}

func TestZstdLimitAcrossFrames(t *testing.T) {
	data := bytes.Repeat([]byte("a"), 70000)
	frame, err := zstdBytes(data, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	in := bytes.Repeat(frame, 2)
	if _, err := unzstdAtMost(in, 2*len(data)-1); !errors.Is(err, ErrChunkTooLarge) {
		t.Errorf("a second frame past the limit: %v, want ErrChunkTooLarge", err)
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
	if n, _, err := zstdCapacity(in.Bytes(), math.MaxInt32); err != nil || n > 1<<20 {
		t.Fatalf("initial reservation %d bytes, %v", n, err)
	}
	got, err := unzstdAtMost(in.Bytes(), len(data))
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("at limit: %d bytes, %v", len(got), err)
	}
	// Whether the limit falls in the last block or an earlier one, the
	// error tells such a chunk from a corrupt one.
	for _, max := range []int{len(data) - 1, len(data) - 200000, 1} {
		if _, err := unzstdAtMost(in.Bytes(), max); !errors.Is(err, ErrChunkTooLarge) {
			t.Errorf("at most %d of %d bytes: %v, want ErrChunkTooLarge", max, len(data), err)
		}
	}
	cut := in.Bytes()[:in.Len()-20]
	if _, err := unzstdAtMost(cut, len(data)); err == nil || errors.Is(err, ErrChunkTooLarge) {
		t.Errorf("truncated chunk: %v", err)
	}
}

// A chunk of many frames allocates about what it decodes to. Making room for
// one frame at a time copied all output before it for each: 128 times the
// chunk for 256 frames (#134).
func TestZstdManyFrames(t *testing.T) {
	const size, frames = 64 << 10, 256
	declared, err := zstdBytes(make([]byte, size), 3, false)
	if err != nil {
		t.Fatal(err)
	}
	whole, err := zstdBytes(make([]byte, size*frames), 3, false)
	if err != nil {
		t.Fatal(err)
	}
	// A run of 64 KiB of zeros in a frame that does not declare its size.
	undeclared := []byte{0x28, 0xb5, 0x2f, 0xfd, 0, 0x38, 3, 0, 8, 0}
	for _, c := range []struct {
		name  string
		in    []byte
		max   int
		times float64 // how much may be allocated for each byte decoded
	}{
		{"one frame", whole, size * frames, 1},
		{"many frames", bytes.Repeat(declared, frames), size * frames, 1},
		{"many frames, no limit", bytes.Repeat(declared, frames), -1, 1},
		// These take the room for the frames after them.
		{"sizes missing, no limit", append(bytes.Repeat(undeclared, frames/2), bytes.Repeat(declared, frames/2)...), -1, 6},
	} {
		var out []byte
		var err error
		n := allocated(func() { out, err = unzstdAtMost(c.in, c.max) })
		if err != nil || len(out) != size*frames {
			t.Fatalf("%s: %d bytes, %v", c.name, len(out), err)
		}
		if most := uint64(c.times*size*frames) + 1<<20; n > most {
			t.Errorf("%s: allocated %d KiB for a chunk of %d KiB, want at most %d", c.name, n>>10, len(out)>>10, most>>10)
		}
	}
}

func TestZstdBlockBounds(t *testing.T) {
	// No declared size, 1 KiB window, then a final RLE block of
	// 1025 bytes or a reserved block type. Only inspect the headers.
	for _, block := range [][]byte{{11, 32, 0, 0}, {7, 0, 0}} {
		frame := append([]byte{0x28, 0xb5, 0x2f, 0xfd, 0, 0}, block...)
		if _, _, err := zstdCapacity(frame, math.MaxInt); err == nil {
			t.Fatalf("accepted invalid block %x", block)
		}
	}
	// A caller's generous limit cannot raise the decoder's 16 GiB ceiling.
	frame := []byte{0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0}
	if _, _, err := zstdCapacity(frame, math.MaxInt); err == nil {
		t.Fatal("accepted frame beyond decoder ceiling")
	}
	// 2 GiB in blocks of 128 KiB are within it. A slice of a 32-bit platform
	// cannot hold them.
	frame = binary.LittleEndian.AppendUint32([]byte{0x28, 0xb5, 0x2f, 0xfd, 0x80, 0x38}, 1<<31)
	frame = append(frame, bytes.Repeat([]byte{2, 0, 16, 0}, 1<<14)...)
	frame[len(frame)-4] = 3 // the last block
	n, _, err := zstdCapacity(frame, -1)
	if math.MaxInt == math.MaxInt32 {
		if !errors.Is(err, ErrChunkTooLarge) {
			t.Errorf("a frame of 2 GiB: %v, want ErrChunkTooLarge", err)
		}
	} else if err != nil || uint64(n) != 1<<31 {
		t.Errorf("a frame of 2 GiB: %d bytes, %v", n, err)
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
		{"behind a shard", ArraySpec{DataType: "string", ChunkShape: shape,
			Codecs: []CodecSpec{Sharding([]uint64{1}, []CodecSpec{Codec("vlen-utf8", nil)}, nil, "end"), Gzip(1)}}, 11},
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
					if !errors.Is(err, ErrChunkTooLarge) {
						t.Errorf("oversized vlen chunk: %v, want ErrChunkTooLarge", err)
					}
					if _, err := r.ReadChunk(ctx, []uint64{0}); !errors.Is(err, ErrChunkTooLarge) {
						t.Errorf("ReadChunk of an oversized vlen chunk: %v, want ErrChunkTooLarge", err)
					}
				} else if err != nil || !slices.Equal(got.Strings, values) {
					t.Fatalf("limit %d: got %v, %v", limit, got, err)
				}
			}
		})
	}
}

// The limit also tells a compressor behind a shard of such chunks where to
// stop. Without it, the shard may decompress to any size.
func TestMaxVlenChunkBytesBehindShard(t *testing.T) {
	doc, err := ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2}, DataType: "string",
		Codecs: []CodecSpec{Sharding([]uint64{1}, []CodecSpec{Codec("vlen-utf8", nil)}, nil, "end"), Gzip(1)}}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	chunk, err := gzipBytes(make([]byte, 16<<20), 1)
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewArray(doc, &fuzzChunks{data: chunk}, &Options{MaxVlenChunkBytes: 100})
	if err != nil {
		t.Fatal(err)
	}
	n := allocated(func() { _, err = a.ReadAll(t.Context()) })
	if !errors.Is(err, ErrChunkTooLarge) || n > 8<<20 {
		t.Errorf("allocated %d KiB: %v, want ErrChunkTooLarge", n>>10, err)
	}
}

var compressors = []CodecSpec{Gzip(5), Codec("numcodecs.zlib", nil), Codec("numcodecs.bz2", nil), Zstd(3), Codec("numcodecs.lz4", nil),
	Blosc("zstd", 5, "shuffle"), Codec("numcodecs.lzma", nil)}

// storedShard lays out a shard with its index at the end, and first unused
// bytes that no entry of the index names.
func storedShard(unused []byte, chunks ...[]byte) []byte {
	out := slices.Clone(unused)
	var index []byte
	for _, c := range chunks {
		index = binary.LittleEndian.AppendUint64(index, uint64(len(out)))
		index = binary.LittleEndian.AppendUint64(index, uint64(len(c)))
		out = append(out, c...)
	}
	return binary.LittleEndian.AppendUint32(append(out, index...), crc32.Checksum(index, castagnoli))
}

// A decompressor behind the sharding codec stops at what a shard can take,
// however the array is read or written (#129). Neither a long list of
// compressors nor shards within shards lift the limit.
func TestDecompressionBehindShard(t *testing.T) {
	const expanded = 16 << 20
	ctx := t.Context()
	shard := func(codecs ...CodecSpec) CodecSpec { return Sharding([]uint64{16}, codecs, nil, "") }
	repeat := func(c CodecSpec) []CodecSpec { return slices.Repeat([]CodecSpec{c}, 20) }
	nested := shard(Bytes(""), Gzip(5))
	for range 20 {
		nested = shard(nested, Gzip(5))
	}
	regular := regularGridJSON("[16]")
	for _, c := range compressors {
		// 16 MiB of zeros, for arrays whose chunks have at most 34 bytes.
		codec, err := NewCodec(c, ChunkSpec{Shape: []uint64{1}, DataType: MustDataType("uint8")})
		if err != nil {
			t.Fatal(err)
		}
		bomb, err := codec.(BytesEncoder).Encode(make([]byte, expanded))
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range []struct {
			name, grid string
			codecs     []CodecSpec
			chunk      []byte
		}{
			{"behind a shard", regular, []CodecSpec{shard(Bytes("")), c}, bomb},
			{"behind compressed inner chunks", regular, []CodecSpec{shard(slices.Concat([]CodecSpec{Bytes("")}, repeat(Gzip(5)))...), c}, bomb},
			{"behind a shard in a shard", regular, []CodecSpec{shard(shard(Bytes("")), c)}, storedShard(nil, bomb)},
			{"behind many shards", regular, []CodecSpec{nested, c}, bomb},
			{"behind many compressors", regular, slices.Concat([]CodecSpec{Bytes("")}, repeat(Gzip(5)), []CodecSpec{c}), bomb},
			// The last shard is no multiple of the inner chunks, which
			// opening such a grid does not notice.
			{"behind an uneven shard", `{"name": "rectilinear", "configuration": {"kind": "inline", "chunk_shapes": [[16, 17]]}}`, []CodecSpec{shard(Bytes("")), c}, bomb},
		} {
			t.Run(c.Name+" "+l.name, func(t *testing.T) {
				codecs, err := marshalPython(codecsJSON(l.codecs), -1)
				if err != nil {
					t.Fatal(err)
				}
				a, err := NewArray([]byte(v3ArrayDoc("[33]", l.grid, string(codecs))), &fuzzChunks{data: l.chunk}, nil)
				if err != nil {
					t.Fatal(err)
				}
				one, _ := FromSlice([]uint64{}, []int16{1})
				for name, use := range map[string]func() error{
					"ReadChunk": func() error { _, err := a.ReadChunk(ctx, []uint64{1}); return err },
					"Get":       func() error { _, err := a.Get(ctx, Index(16)); return err },
					"Set":       func() error { return a.Set(ctx, one, Index(16)) },
				} {
					n := allocated(func() { err = use() })
					if err == nil || l.grid == regular && !errors.Is(err, ErrChunkTooLarge) {
						t.Errorf("%s of a %d-byte chunk that decompresses to 16 MiB: %v, want ErrChunkTooLarge", name, len(l.chunk), err)
					}
					if n > expanded/2 {
						t.Errorf("%s of a %d-byte chunk allocated %d KiB before failing with: %v", name, len(l.chunk), n>>10, err)
					}
				}
			})
		}
	}
}

// The limit leaves room for all that a shard can hold: inner chunks no codec
// makes smaller, with more framing than data, and unused space. That matters
// most where the compressor behind it packs all this tightly, so that the
// stored size says little.
func TestShardBehindCompressorReads(t *testing.T) {
	ctx := t.Context()
	noise, ones := make([]byte, 256<<10), bytes.Repeat([]byte{1}, 256<<10)
	rand.NewChaCha8([32]byte{}).Read(noise)
	// Of all built-in compressors this one adds most to a small chunk.
	xz := CodecJSON("numcodecs.lzma", `{"format": 1, "check": 10, "filters": [{"id": 3, "dist": 4}, {"id": 4}, {"id": 7}, {"id": 33, "preset": 1}]}`)
	single := Sharding([]uint64{1}, []CodecSpec{Bytes(""), xz}, nil, "end")
	for _, c := range []CodecSpec{Gzip(5), Zstd(3), Codec("numcodecs.lz4", nil)} {
		for _, l := range []struct {
			name   string
			n      uint64
			codecs []CodecSpec
		}{
			{"one shard", 1024, []CodecSpec{Sharding([]uint64{256}, []CodecSpec{Bytes("")}, nil, "start"), c}},
			{"one-element chunks", 1024, []CodecSpec{single, c}},
			{"shard in a shard", 1024, []CodecSpec{Sharding([]uint64{64}, []CodecSpec{single, c}, nil, "end"), c}},
			{"several compressors", 1024, []CodecSpec{single, c, xz, Crc32c(), c}},
			{"base64 inside", 128 << 10, []CodecSpec{Sharding([]uint64{32 << 10}, []CodecSpec{Bytes(""), Codec("numcodecs.base64", nil)}, nil, "end"), c}},
		} {
			t.Run(c.Name+" "+l.name, func(t *testing.T) {
				a, err := CreateArray(ctx, NewMemoryStore(), "", ArraySpec{Shape: []uint64{l.n}, ChunkShape: []uint64{l.n}, DataType: "uint8", Codecs: l.codecs}, nil)
				if err != nil {
					t.Fatal(err)
				}
				for _, want := range [][]byte{noise[:l.n], ones[:l.n]} {
					data, _ := FromSlice([]uint64{l.n}, want)
					if err := a.Set(ctx, data); err != nil {
						t.Fatal(err)
					}
					if got, err := a.ReadAll(ctx); err != nil || !bytes.Equal(got.Data, want) {
						t.Fatalf("ReadAll of %d...: %v", want[:4], err)
					}
				}
			})
		}
		t.Run(c.Name+" unused space", func(t *testing.T) {
			codec, err := NewCodec(c, ChunkSpec{Shape: []uint64{1}, DataType: MustDataType("uint8")})
			if err != nil {
				t.Fatal(err)
			}
			for _, l := range []struct {
				n      uint64
				unused []byte
			}{
				{16, ones[:60<<10]},
				{128 << 10, ones[:128<<10]},
				{4 << 10, noise},
				{32 << 10, bytes.Repeat(noise[:32<<10], 7)}, // old copies of the same data
			} {
				doc, err := ArraySpec{Shape: []uint64{l.n}, ChunkShape: []uint64{l.n}, DataType: "uint8",
					Codecs: []CodecSpec{Sharding([]uint64{l.n / 2}, []CodecSpec{Bytes("")}, nil, "end"), c}}.Metadata()
				if err != nil {
					t.Fatal(err)
				}
				chunk, err := codec.(BytesEncoder).Encode(storedShard(l.unused, noise[:l.n/2], noise[l.n/2:l.n]))
				if err != nil {
					t.Fatal(err)
				}
				a, err := NewArray(doc, &fuzzChunks{data: chunk}, nil)
				if err != nil {
					t.Fatal(err)
				}
				if got, err := a.ReadAll(ctx); err != nil || !bytes.Equal(got.Data, noise[:l.n]) {
					t.Fatalf("a shard of %d bytes and %d unused ones: %v", l.n, len(l.unused), err)
				}
			}
		})
	}
}

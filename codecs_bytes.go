package zarr

import (
	"bytes"
	"compress/bzip2"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/adler32"
	"hash/crc32"
	"io"
	"math"
	"slices"
	"sync"

	"github.com/klauspost/compress/zstd"
	"github.com/solomonsealed/zarr-go/internal/inflate"
	"github.com/solomonsealed/zarr-go/internal/zstdenc"
)

// Bytes-to-bytes codecs: compressors and checksums, as Zarr v3 core codecs
// (gzip, zstd, blosc, crc32c) and numcodecs codecs ("numcodecs.<id>" in
// Zarr v3, "<id>" in Zarr v2).

// bytesFuncs is a bytes-to-bytes codec built from functions.
type bytesFuncs struct {
	name string
	dec  func([]byte) ([]byte, error)
	enc  func([]byte) ([]byte, error)
	// decMax, if set, is dec for a chunk that may decode to at most max
	// bytes: it stops reading past that, so that a small chunk cannot make
	// it allocate much more than its array holds.
	decMax func(in []byte, max int) ([]byte, error)
	// overhead, if >= 0, is the fixed number of bytes encoding adds.
	overhead int
	// fresh is true if dec always returns a new buffer, never its input
	// or part of it.
	fresh bool
}

func (c bytesFuncs) Decode(in []byte) ([]byte, error) { return c.dec(in) }

func (c bytesFuncs) Encode(in []byte) ([]byte, error) {
	if c.enc == nil {
		return nil, fmt.Errorf("%w: encoding with codec %q", ErrUnsupported, c.name)
	}
	return c.enc(in)
}

// sizedBytesFuncs is a bytesFuncs whose encoded size is fixed.
type sizedBytesFuncs struct{ bytesFuncs }

func (c sizedBytesFuncs) EncodedSize(n int) int { return n + c.overhead }

func registerBytes(names []string, f func(cfg json.RawMessage, in ChunkSpec, name string) (BytesCodec, error)) {
	for _, name := range names {
		RegisterCodec(name, func(cfg json.RawMessage, in ChunkSpec) (any, error) { return f(cfg, in, name) })
	}
}

func init() {
	registerBytes([]string{"gzip", "numcodecs.gzip"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		c := struct {
			Level int `json:"level"`
		}{Level: 5}
		if name != "gzip" {
			c.Level = 1 // numcodecs' default
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		if c.Level < 0 || c.Level > 9 {
			return nil, fmt.Errorf("gzip level %d out of range", c.Level)
		}
		return bytesFuncs{name: name, fresh: true, dec: unbounded(gunzip), decMax: gunzip, enc: func(in []byte) ([]byte, error) { return gzipBytes(in, c.Level) }}, nil
	})
	registerBytes([]string{"numcodecs.zlib"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		c := struct {
			Level int `json:"level"`
		}{Level: 1}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		return bytesFuncs{name: name, fresh: true, dec: unbounded(unzlib), decMax: unzlib, enc: func(in []byte) ([]byte, error) { return zlibBytes(in, c.Level) }}, nil
	})
	registerBytes([]string{"zstd", "numcodecs.zstd"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		var c struct {
			Level    int  `json:"level"`
			Checksum bool `json:"checksum"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		return bytesFuncs{name: name, fresh: true, dec: unzstd, decMax: unzstdAtMost, enc: func(in []byte) ([]byte, error) { return zstdBytes(in, c.Level, c.Checksum) }}, nil
	})
	registerBytes([]string{"blosc", "numcodecs.blosc"}, func(cfg json.RawMessage, in ChunkSpec, name string) (BytesCodec, error) {
		// numcodecs takes the type size from the buffer it is given:
		// zarr-python's v3 wrapper passes bytes (size 1), Zarr v2 the
		// array. The core codec's configuration has it.
		size := in.DataType.Size
		if name == "numcodecs.blosc" && !in.v2 {
			size = 1
		}
		o, err := parseBloscConfig(cfg, size)
		if err != nil {
			return nil, err
		}
		return bytesFuncs{name: name, fresh: true, dec: unbounded(bloscDecompress), decMax: bloscDecompress, enc: func(b []byte) ([]byte, error) { return bloscCompress(b, o) }}, nil
	})
	registerBytes([]string{"numcodecs.bz2"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		c := struct {
			Level int `json:"level"`
		}{Level: 1}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		if c.Level < 1 || c.Level > 9 {
			return nil, fmt.Errorf("bz2 level %d out of range", c.Level)
		}
		return bytesFuncs{name: name, fresh: true, dec: unbounded(unbzip2), decMax: unbzip2, enc: func(in []byte) ([]byte, error) { return bz2Compress(in, c.Level) }}, nil
	})
	registerBytes([]string{"numcodecs.lzma"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		c := struct {
			Format  int             `json:"format"`
			Check   int             `json:"check"`
			Preset  *int64          `json:"preset"`
			Filters json.RawMessage `json:"filters"`
		}{Format: 1, Check: -1}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		filters, err := parseLZMAFilters(c.Filters)
		if err != nil {
			return nil, err
		}
		preset := int64(-1)
		if c.Preset != nil {
			preset = *c.Preset
		}
		decode := func(in []byte, max int) ([]byte, error) { return lzmaDecompress(in, c.Format, filters, max) }
		return bytesFuncs{name: name, fresh: true, dec: unbounded(decode), decMax: decode,
			enc: func(in []byte) ([]byte, error) { return lzmaCompress(in, c.Format, c.Check, preset, filters) },
		}, nil
	})
	registerBytes([]string{"numcodecs.lz4"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		c := struct {
			Acceleration int `json:"acceleration"`
		}{Acceleration: 1}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		return bytesFuncs{name: name, fresh: true, dec: unlz4Numcodecs, decMax: unlz4AtMost, enc: func(in []byte) ([]byte, error) {
			block, err := lz4CompressFast(in, c.Acceleration)
			if err != nil {
				return nil, err
			}
			return append(binary.LittleEndian.AppendUint32(nil, uint32(len(in))), block...), nil
		}}, nil
	})
	registerBytes([]string{"numcodecs.base64"}, func(json.RawMessage, ChunkSpec, string) (BytesCodec, error) {
		return bytesFuncs{name: "base64", fresh: true,
			dec: func(in []byte) ([]byte, error) {
				out := make([]byte, base64.StdEncoding.DecodedLen(len(in)))
				n, err := base64.StdEncoding.Decode(out, in)
				return out[:n], err
			},
			enc: func(in []byte) ([]byte, error) {
				out := make([]byte, base64.StdEncoding.EncodedLen(len(in)))
				base64.StdEncoding.Encode(out, in)
				return out, nil
			}}, nil
	})
	registerBytes([]string{"numcodecs.shuffle"}, func(cfg json.RawMessage, in ChunkSpec, name string) (BytesCodec, error) {
		var c struct {
			ElementSize *int `json:"elementsize"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		size := in.DataType.Size // zarr-python fills in the item size
		if c.ElementSize != nil {
			size = *c.ElementSize
		}
		apply := func(f func(int, []byte, []byte)) func([]byte) ([]byte, error) {
			return func(in []byte) ([]byte, error) {
				if size <= 1 || len(in) == 0 {
					return in, nil
				}
				if len(in)%size != 0 {
					return nil, fmt.Errorf("zarr: shuffle buffer of %d bytes is not a multiple of elementsize %d", len(in), size)
				}
				out := make([]byte, len(in))
				f(size, in, out)
				return out, nil
			}
		}
		return sizedBytesFuncs{bytesFuncs{name: name, dec: apply(unshuffle), enc: apply(shuffle)}}, nil
	})

	// Checksums. numcodecs' default location is "start", except "end" for
	// CRC32C; fletcher32 and jenkins_lookup3 always append.
	crc32cSum := func(b []byte) uint32 { return crc32.Checksum(b, castagnoli) }
	checksum := func(defaultLocation string, sum func([]byte) uint32) func(json.RawMessage, ChunkSpec, string) (BytesCodec, error) {
		return func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
			var c struct {
				Location string `json:"location"`
			}
			if err := parseConfig(cfg, &c); err != nil {
				return nil, err
			}
			if c.Location == "" {
				c.Location = defaultLocation
			}
			if c.Location != "start" && c.Location != "end" {
				return nil, fmt.Errorf("invalid checksum location %q", c.Location)
			}
			return sizedBytesFuncs{bytesFuncs{name: name, overhead: 4,
				dec: func(in []byte) ([]byte, error) { return stripChecksum(in, c.Location, name, sum) },
				enc: func(in []byte) ([]byte, error) { return addChecksum(in, c.Location, sum), nil }}}, nil
		}
	}
	registerBytes([]string{"crc32c"}, func(cfg json.RawMessage, in ChunkSpec, name string) (BytesCodec, error) {
		return checksum("end", crc32cSum)(nil, in, name)
	})
	registerBytes([]string{"numcodecs.crc32c"}, checksum("end", crc32cSum))
	registerBytes([]string{"numcodecs.crc32"}, checksum("start", crc32.ChecksumIEEE))
	registerBytes([]string{"numcodecs.adler32"}, checksum("start", adler32.Checksum))
	registerBytes([]string{"numcodecs.fletcher32"}, func(json.RawMessage, ChunkSpec, string) (BytesCodec, error) {
		return checksum("end", fletcher32)(nil, ChunkSpec{}, "fletcher32")
	})
	registerBytes([]string{"numcodecs.jenkins_lookup3"}, func(cfg json.RawMessage, _ ChunkSpec, name string) (BytesCodec, error) {
		var c struct {
			InitVal uint32          `json:"initval"`
			Prefix  json.RawMessage `json:"prefix"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		var prefix []byte
		if len(c.Prefix) > 0 && string(c.Prefix) != "null" {
			var ok bool
			if prefix, ok = parseBytesFill(c.Prefix); !ok {
				return nil, fmt.Errorf("invalid jenkins_lookup3 prefix %s", c.Prefix)
			}
		}
		sum := func(b []byte) uint32 {
			if prefix != nil {
				b = append(append([]byte(nil), prefix...), b...)
			}
			return jenkinsLookup3(b, c.InitVal)
		}
		return checksum("end", sum)(nil, ChunkSpec{}, name)
	})
}

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

func stripChecksum(in []byte, location, kind string, sum func([]byte) uint32) ([]byte, error) {
	if len(in) < 4 {
		return nil, fmt.Errorf("zarr: %s buffer too short", kind)
	}
	var data, stored []byte
	if location == "end" {
		data, stored = in[:len(in)-4], in[len(in)-4:]
	} else {
		data, stored = in[4:], in[:4]
	}
	if got, want := sum(data), binary.LittleEndian.Uint32(stored); got != want {
		return nil, fmt.Errorf("zarr: %s checksum mismatch (stored %08x, computed %08x)", kind, want, got)
	}
	return data, nil
}

func addChecksum(in []byte, location string, sum func([]byte) uint32) []byte {
	cs := binary.LittleEndian.AppendUint32(nil, sum(in))
	if location == "end" {
		return append(append(make([]byte, 0, len(in)+4), in...), cs...)
	}
	return append(cs, in...)
}

// fletcher32 is numcodecs' Fletcher-32, HDF5's variant: big-endian 16-bit
// words, a trailing odd byte as the high byte of a final word.
func fletcher32(data []byte) uint32 {
	var sum1, sum2 uint32
	words := len(data) / 2
	for i := 0; i < words; {
		n := min(360, words-i)
		for ; n > 0; n-- {
			sum1 += uint32(binary.BigEndian.Uint16(data[2*i:]))
			sum2 += sum1
			i++
		}
		sum1 = (sum1 & 0xffff) + (sum1 >> 16)
		sum2 = (sum2 & 0xffff) + (sum2 >> 16)
	}
	if len(data)%2 == 1 {
		sum1 += uint32(data[len(data)-1]) << 8
		sum2 += sum1
		sum1 = (sum1 & 0xffff) + (sum1 >> 16)
		sum2 = (sum2 & 0xffff) + (sum2 >> 16)
	}
	sum1 = (sum1 & 0xffff) + (sum1 >> 16)
	sum2 = (sum2 & 0xffff) + (sum2 >> 16)
	return sum2<<16 | sum1
}

// jenkinsLookup3 is Bob Jenkins' hashlittle (lookup3.c) as HDF5 and
// numcodecs use it.
func jenkinsLookup3(k []byte, initval uint32) uint32 {
	rot := func(x uint32, n uint) uint32 { return x<<n | x>>(32-n) }
	a := 0xdeadbeef + uint32(len(k)) + initval
	b, c := a, a
	for len(k) > 12 {
		a += uint32(k[0]) | uint32(k[1])<<8 | uint32(k[2])<<16 | uint32(k[3])<<24
		b += uint32(k[4]) | uint32(k[5])<<8 | uint32(k[6])<<16 | uint32(k[7])<<24
		c += uint32(k[8]) | uint32(k[9])<<8 | uint32(k[10])<<16 | uint32(k[11])<<24
		// mix
		a -= c
		a ^= rot(c, 4)
		c += b
		b -= a
		b ^= rot(a, 6)
		a += c
		c -= b
		c ^= rot(b, 8)
		b += a
		a -= c
		a ^= rot(c, 16)
		c += b
		b -= a
		b ^= rot(a, 19)
		a += c
		c -= b
		c ^= rot(b, 4)
		b += a
		k = k[12:]
	}
	if len(k) == 0 {
		return c
	}
	var tail [12]byte
	copy(tail[:], k)
	a += uint32(tail[0]) | uint32(tail[1])<<8 | uint32(tail[2])<<16 | uint32(tail[3])<<24
	b += uint32(tail[4]) | uint32(tail[5])<<8 | uint32(tail[6])<<16 | uint32(tail[7])<<24
	c += uint32(tail[8]) | uint32(tail[9])<<8 | uint32(tail[10])<<16 | uint32(tail[11])<<24
	// final
	c ^= b
	c -= rot(b, 14)
	a ^= c
	a -= rot(c, 11)
	b ^= a
	b -= rot(a, 25)
	c ^= b
	c -= rot(b, 16)
	a ^= c
	a -= rot(c, 4)
	b ^= a
	b -= rot(a, 14)
	c ^= b
	c -= rot(b, 24)
	return c
}

// unbounded returns dec with no limit on what it decodes.
func unbounded(dec func(in []byte, max int) ([]byte, error)) func([]byte) ([]byte, error) {
	return func(in []byte) ([]byte, error) { return dec(in, -1) }
}

// readAtMost reads all of r, or fails once r has given more than max bytes.
// A negative max is no limit.
func readAtMost(r io.Reader, max int) ([]byte, error) {
	if max < 0 || int64(max) == math.MaxInt64 {
		return io.ReadAll(r)
	}
	out, err := io.ReadAll(io.LimitReader(r, int64(max)+1))
	if err == nil && len(out) > max {
		return nil, errTooLarge(max)
	}
	return out, err
}

func errTooLarge(max int) error {
	return fmt.Errorf("%w: it decompresses to more than %d bytes", ErrChunkTooLarge, max)
}

func gunzip(in []byte, max int) ([]byte, error) {
	out, err := inflate.Gzip([]byte{}, in, max)
	if err != nil {
		return nil, fmt.Errorf("zarr: gzip: %w", inflateError(err, max))
	}
	return out, nil
}

func unzlib(in []byte, max int) ([]byte, error) {
	out, err := inflate.Zlib([]byte{}, in, max)
	if err != nil {
		return nil, fmt.Errorf("zarr: zlib: %w", inflateError(err, max))
	}
	return out, nil
}

// inflateError names the limit, max, in the error for a chunk that exceeds it.
func inflateError(err error, max int) error {
	if err == inflate.ErrTooLong {
		return errTooLarge(max)
	}
	return err
}

func unbzip2(in []byte, max int) ([]byte, error) {
	out, err := readAtMost(bzip2.NewReader(bytes.NewReader(in)), max)
	if err != nil {
		return nil, fmt.Errorf("zarr: bz2: %w", err)
	}
	return out, nil
}

// Writers and buffers reused across encodes, as internal/blosc does: a
// deflate writer allocates about 1 MB of state.
var (
	gzipWriters    deflatePools
	zlibWriters    deflatePools
	huffmanWriters deflatePools // *flate.Writer, only flate.HuffmanOnly
	deflateBufs    = sync.Pool{New: func() any { return new(bytes.Buffer) }}
)

// deflatePools holds writers by level + 2, from flate.HuffmanOnly (-2) to 9.
type deflatePools [12]sync.Pool

type deflateWriter interface {
	io.WriteCloser
	Flush() error
	Reset(io.Writer)
}

const (
	// deflateBlock is what compress/flate compresses at a time at levels 1 to 6.
	deflateBlock = 65535
	// smallestCoded is the size from which a block is worth a code of its own.
	smallestCoded = 1 << 10
)

// deflate compresses in with a writer from pools, or a new one if there is none.
// The result is a copy the caller owns.
//
// At levels 1 to 6, compress/flate stores a block as it is if it finds no match
// in it (from Go 1.27 on). Measured numbers seldom repeat, but their signs and
// exponents hardly vary, so a code for single bytes saves about a fifth. C zlib
// always tries one. So at these levels, a block that did not get smaller is
// replaced by one with such a code.
func deflate[W deflateWriter](pools *deflatePools, in []byte, level int, newWriter func(io.Writer, int) (W, error)) ([]byte, error) {
	buf := deflateBufs.Get().(*bytes.Buffer)
	defer deflateBufs.Put(buf)
	buf.Reset()
	w, err := pooledWriter(pools, buf, level, newWriter)
	if err != nil {
		return nil, err
	}
	if level != flate.NoCompression && level <= 6 {
		w.Write(nil) // the header
		for len(in) >= smallestCoded {
			block := in[:min(len(in), deflateBlock)]
			start := buf.Len()
			w.Write(block)
			// This ends the block at a whole byte, so another one fits in its
			// place. Later blocks can refer to its data in any case.
			if err := w.Flush(); err != nil {
				return nil, err
			}
			if buf.Len()-start >= len(block) {
				if err := codeBlock(buf, start, block); err != nil {
					return nil, err
				}
			}
			in = in[len(block):]
		}
	}
	w.Write(in)
	if err := w.Close(); err != nil {
		return nil, err
	}
	pools[level+2].Put(w)
	return bytes.Clone(buf.Bytes()), nil
}

func pooledWriter[W deflateWriter](pools *deflatePools, buf *bytes.Buffer, level int, newWriter func(io.Writer, int) (W, error)) (W, error) {
	if w, ok := pools[level+2].Get().(W); ok {
		w.Reset(buf)
		return w, nil
	}
	return newWriter(buf, level)
}

// codeBlock replaces the block of a deflate stream from start on, which holds
// data, by one that codes each byte, if that is shorter.
func codeBlock(buf *bytes.Buffer, start int, data []byte) error {
	coded := deflateBufs.Get().(*bytes.Buffer)
	defer deflateBufs.Put(coded)
	coded.Reset()
	w, err := pooledWriter(&huffmanWriters, coded, flate.HuffmanOnly, flate.NewWriter)
	if err != nil {
		return err
	}
	w.Write(data)
	if err := w.Flush(); err != nil {
		return err
	}
	huffmanWriters[flate.HuffmanOnly+2].Put(w)
	if coded.Len() < buf.Len()-start {
		buf.Truncate(start)
		buf.Write(coded.Bytes())
	}
	return nil
}

func gzipBytes(in []byte, level int) ([]byte, error) {
	out, err := deflate(&gzipWriters, in, level, gzip.NewWriterLevel)
	if err != nil {
		return nil, fmt.Errorf("zarr: gzip: %w", err)
	}
	return out, nil
}

func zlibBytes(in []byte, level int) ([]byte, error) {
	out, err := deflate(&zlibWriters, in, min(max(level, -1), 9), zlib.NewWriterLevel)
	if err != nil {
		return nil, fmt.Errorf("zarr: zlib: %w", err)
	}
	return out, nil
}

const (
	// zstdMaxDecoded is the most that a chunk decodes to: 16 GiB, or on
	// 32-bit platforms what still fits an int with zstdSpare.
	zstdMaxDecoded = uint64(min(1<<34, math.MaxInt-zstdSpare))
	zstdBlockSize  = 128 << 10
	// zstdSpare is the room behind the data that DecodeAll needs to decode
	// the end as fast as the rest.
	zstdSpare = 16
)

func zstdReader(limited bool) func() (*zstd.Decoder, error) {
	return sync.OnceValues(func() (*zstd.Decoder, error) {
		return zstd.NewReader(nil, zstd.WithDecoderConcurrency(0), zstd.WithDecoderMaxMemory(zstdMaxDecoded), zstd.WithDecodeAllCapLimit(limited))
	})
}

var (
	zstdUnlimited = zstdReader(false)
	zstdLimited   = zstdReader(true)
)

func unzstd(in []byte) ([]byte, error) {
	return unzstdAtMost(in, -1)
}

func unzstdAtMost(in []byte, maxBytes int) ([]byte, error) {
	n, limited, err := zstdCapacity(in, maxBytes)
	if err != nil {
		return nil, err
	}
	if !limited {
		return unzstdFrames(in, n)
	}
	dec, err := zstdLimited()
	if err != nil {
		return nil, err
	}
	for {
		out, err := dec.DecodeAll(in, make([]byte, 0, n))
		if len(out) > maxBytes || n >= maxBytes && err == zstd.ErrDecoderSizeExceeded {
			return nil, fmt.Errorf("zarr: zstd: %w: decoded size exceeds %d bytes", ErrChunkTooLarge, maxBytes)
		}
		if err == nil {
			return out, nil
		}
		// A frame header can reject a short destination up front. A
		// compressed block can also hit the cap partway through decoding,
		// returning a block error with the preceding blocks in out.
		if err != zstd.ErrDecoderSizeExceeded && n-len(out) > zstdBlockSize {
			return nil, fmt.Errorf("zarr: zstd: %w", err)
		}
		if n < maxBytes {
			n += min(n, maxBytes-n)
		} else {
			// Room for one more block: whether that decodes tells a chunk
			// that is too large from a corrupt one.
			n = maxBytes + zstdBlockSize + 1
		}
	}
}

// unzstdFrames decodes a chunk that zstdCapacity has checked and that needs
// no limit on the capacity. size is the sum of the sizes its frames declare.
//
// It takes one frame at a time and makes room as append does. DecodeAll makes
// room for one frame only and copies all output before it to do so, which
// takes quadratic time for a chunk of many frames.
func unzstdFrames(in []byte, size int) ([]byte, error) {
	dec, err := zstdUnlimited()
	if err != nil {
		return nil, err
	}
	out := []byte{}
	if size > 0 {
		out = make([]byte, 0, size+zstdSpare)
	}
	for len(in) > 0 {
		f, err := readZstdFrame(in, zstdMaxDecoded-uint64(len(out)))
		if err != nil {
			return nil, err
		}
		if f.size > 0 {
			// There is room unless frames that declare no size took it.
			out = slices.Grow(out, int(f.size)+zstdSpare)
		}
		if out, err = dec.DecodeAll(in[:len(in)-len(f.rest)], out); err != nil {
			return nil, fmt.Errorf("zarr: zstd: %w", err)
		}
		if uint64(len(out)) > zstdMaxDecoded {
			return nil, fmt.Errorf("zarr: zstd: %w", zstd.ErrDecoderSizeExceeded)
		}
		in = f.rest
	}
	return out, nil
}

// zstdCapacity checks the declared sizes against the chunk limit and the
// blocks in each frame, and returns the capacity to decode with. If limited
// is false, that is the sum of the declared sizes: DecodeAll enforces them
// and its own memory ceiling. If it is true, some frame does not declare a
// size and the capacity has to stop the decoder at the chunk limit; n is then
// a first guess of at most 1 MiB.
func zstdCapacity(in []byte, maxBytes int) (n int, limited bool, err error) {
	limit := zstdMaxDecoded
	if maxBytes >= 0 {
		limit = min(limit, uint64(maxBytes))
	}
	var total uint64
	unknown := false
	for len(in) > 0 {
		f, err := readZstdFrame(in, limit-total)
		if err != nil {
			return 0, false, err
		}
		total += f.size
		unknown = unknown || f.unknown
		in = f.rest
	}
	if unknown && limit < zstdMaxDecoded {
		return min(maxBytes, 1<<20), true, nil
	}
	return int(total), false, nil
}

// zstdFrameInfo is what the headers of a frame say.
type zstdFrameInfo struct {
	size    uint64 // of the decoded data, 0 if the frame does not declare it
	unknown bool   // the frame does not declare it
	rest    []byte // the input after the frame
}

// readZstdFrame reads the headers of the frame, or skippable frame, that in
// starts with. The size it declares must be within limit and what its blocks
// can hold.
func readZstdFrame(in []byte, limit uint64) (zstdFrameInfo, error) {
	var h zstd.Header
	rest, err := h.DecodeAndStrip(in)
	if err != nil {
		return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: %w", err)
	}
	if h.Skippable {
		if uint64(h.SkippableSize) > uint64(len(rest)) {
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: truncated skippable frame")
		}
		return zstdFrameInfo{rest: rest[h.SkippableSize:]}, nil
	}
	if h.FrameContentSize > limit {
		return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: %w: a frame declares %d bytes, more than the %d left", ErrChunkTooLarge, h.FrameContentSize, limit)
	}
	maxBlock := uint64(zstdBlockSize)
	if !h.SingleSegment {
		maxBlock = min(maxBlock, h.WindowSize)
	}
	var bound uint64
	for last := false; !last; {
		if len(rest) < 3 {
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: truncated block header")
		}
		bh := uint32(rest[0]) | uint32(rest[1])<<8 | uint32(rest[2])<<16
		size := int(bh >> 3)
		if uint64(size) > maxBlock {
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: block size %d exceeds %d", size, maxBlock)
		}
		switch bh >> 1 & 3 {
		case 0: // raw
			bound += uint64(size)
		case 1: // RLE
			bound += uint64(size)
			size = 1
		case 2: // compressed
			bound += maxBlock
		default:
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: reserved block type")
		}
		if len(rest) < 3+size {
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: truncated block")
		}
		rest, last = rest[3+size:], bh&1 != 0
	}
	if h.FrameContentSize > bound {
		return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: frame content size %d exceeds what its blocks can hold", h.FrameContentSize)
	}
	if h.HasCheckSum {
		if len(rest) < 4 {
			return zstdFrameInfo{}, fmt.Errorf("zarr: zstd: truncated checksum")
		}
		rest = rest[4:]
	}
	return zstdFrameInfo{size: h.FrameContentSize, unknown: !h.HasFCS, rest: rest}, nil
}

// zstdBytes compresses one frame. Level follows zstd's numbering (0 means
// the default, 3; negative levels are the fastest); checksum adds the
// frame checksum.
func zstdBytes(in []byte, level int, checksum bool) ([]byte, error) {
	if level == 0 {
		level = 3
	}
	return zstdenc.Compress(in, zstdenc.Options{Level: zstd.EncoderLevelFromZstd(level), Checksum: checksum})
}

// unlz4Numcodecs decodes numcodecs' LZ4 framing: a little-endian uint32
// uncompressed size followed by one LZ4 block.
func unlz4Numcodecs(in []byte) ([]byte, error) {
	return unlz4AtMost(in, -1)
}

func unlz4AtMost(in []byte, max int) ([]byte, error) {
	if len(in) < 4 {
		return nil, fmt.Errorf("zarr: lz4 buffer too short")
	}
	n := binary.LittleEndian.Uint32(in)
	// An LZ4 block decodes to at most 255 bytes per input byte (plus a
	// few literals).
	if max >= 0 && uint64(n) > uint64(max) {
		return nil, fmt.Errorf("zarr: lz4: %w: decoded size %d exceeds %d bytes", ErrChunkTooLarge, n, max)
	}
	if n > 1<<31 || uint64(n) > math.MaxInt || uint64(n) > 255*uint64(len(in))+16 {
		return nil, fmt.Errorf("zarr: lz4 header claims %d bytes", n)
	}
	out := make([]byte, n)
	if err := lz4Decompress(in[4:], out); err != nil {
		return nil, err
	}
	return out, nil
}

// shuffle groups byte j of every element together (the inverse of unshuffle).
func shuffle(typesize int, src, dst []byte) {
	n := len(src) / typesize
	for j := 0; j < typesize; j++ {
		row := dst[j*n : (j+1)*n]
		for i := range row {
			row[i] = src[i*typesize+j]
		}
	}
	copy(dst[n*typesize:], src[n*typesize:])
}

// unshuffle reverses shuffle. Trailing bytes that do not form a whole
// element are copied.
func unshuffle(typesize int, src, dst []byte) {
	n := len(src) / typesize
	for j := 0; j < typesize; j++ {
		row := src[j*n : (j+1)*n]
		for i, b := range row {
			dst[i*typesize+j] = b
		}
	}
	copy(dst[n*typesize:], src[n*typesize:])
}

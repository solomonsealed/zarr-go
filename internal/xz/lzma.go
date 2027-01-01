package xz

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"sync"

	"github.com/ulikunitz/xz/lzma"
)

const minDictCap = 4096

// lzma2BufSize is the encoder lookahead buffer for LZMA2: an uncompressed
// chunk holds at most 64 KiB + 2 bytes, so this guarantees the copy-back.
const lzma2BufSize = 1<<16 + 1<<12

// sizes describes what is known about the output size of an LZMA stream.
type sizes struct {
	known int64 // exact size from the stream itself (header), or -1
	hint  int64 // expected size from elsewhere (the .xz index), or -1
}

var unknownSizes = sizes{-1, -1}

// outputHint is the output size to preallocate: the expected size, but
// not more than max(1 MiB, 64*inputLen) so that a lying header or index
// cannot force a huge allocation up front (larger outputs grow normally).
func outputHint(sz sizes, inputLen int) int {
	h := sz.known
	if h < 0 {
		h = sz.hint
	}
	if h < 0 {
		return 0
	}
	return int(min(h, max(1<<20, 64*int64(inputLen))))
}

// room returns how many bytes out can still take, or -1 if maxBytes is no
// limit, and out with space for the output size expected.
func room(out []byte, sz sizes, inputLen, maxBytes int) ([]byte, int) {
	hint := outputHint(sz, inputLen)
	left := -1
	if maxBytes >= 0 {
		left = maxBytes - len(out)
		hint = min(hint, left)
	}
	if len(out) == 0 && cap(out) < hint {
		return make([]byte, 0, hint), left
	}
	return slices.Grow(out, hint), left
}

// lzmaStates holds decoder states, 28 KB each, for reuse.
var lzmaStates = sync.Pool{New: func() any { return new(lzmaState) }}

// decodeLZMA2 decodes an LZMA2 chunk sequence (up to and including its end
// marker) from the start of in, appending the output to out. It returns the
// number of input bytes consumed.
func decodeLZMA2(out, in []byte, dictSize uint32, sz sizes, maxBytes int) ([]byte, int, error) {
	if dictSize > MaxDictSize {
		return out, 0, errorf(ErrMemLimit, "LZMA2 dictionary size %d exceeds %d", dictSize, uint32(MaxDictSize))
	}
	s := lzmaStates.Get().(*lzmaState)
	defer lzmaStates.Put(s)
	start := len(out)
	out, _ = room(out, sz, len(in), maxBytes)
	base := start // where the dictionary starts
	needDict, needProps := true, true
	pos := 0
	for {
		if pos >= len(in) {
			return out, 0, ErrTruncated
		}
		control := in[pos]
		if control == 0 {
			pos++
			break
		}
		head := 3
		switch {
		case control == 1 || control >= 0xE0: // the dictionary starts anew
			needDict, needProps = false, true
			base = len(out)
		case needDict:
			return out, 0, errorf(ErrCorrupt, "the first LZMA2 chunk does not reset the dictionary")
		}
		if control >= 0x80 {
			head = 5
			if control >= 0xC0 {
				head = 6
			} else if needProps {
				return out, 0, errorf(ErrCorrupt, "LZMA2 chunk without properties")
			}
		} else if control > 2 {
			return out, 0, errorf(ErrCorrupt, "invalid LZMA2 control byte 0x%02x", control)
		}
		if len(in)-pos < head {
			return out, 0, ErrTruncated
		}
		hdr := in[pos : pos+head]
		pos += head
		size := int(binary.BigEndian.Uint16(hdr[1:])) + 1
		if control >= 0x80 {
			size += int(control&0x1F) << 16
		}
		if sz.known >= 0 && int64(len(out)-start+size) > sz.known {
			return out, 0, errorf(ErrCorrupt, "uncompressed data exceeds the declared size %d", sz.known)
		}
		// A chunk that exceeds the limit is decoded up to it, as the data may
		// be corrupt before.
		whole := size
		if maxBytes >= 0 {
			size = min(size, maxBytes-len(out))
		}
		if control < 0x80 {
			if len(in)-pos < size {
				return out, 0, ErrTruncated
			}
			if size < whole {
				return out, 0, ErrOutputLimit
			}
			out = append(out, in[pos:pos+size]...)
			pos += size
			continue
		}
		csize := int(binary.BigEndian.Uint16(hdr[3:])) + 1
		if control >= 0xC0 {
			p := hdr[5]
			lc, lp, pb := uint32(p)%9, uint32(p)%45/9, uint32(p)/45
			if p >= 225 || lc+lp > 4 {
				return out, 0, errorf(ErrCorrupt, "invalid LZMA2 properties byte 0x%02x", p)
			}
			s.setProps(lc, lp, pb)
			needProps = false
		}
		if control >= 0xA0 {
			s.reset()
		}
		chunk := in[pos:min(pos+csize, len(in))]
		var r rangeDecoder
		err := r.init(chunk)
		if err == nil {
			out = slices.Grow(out, size) // at most 2 MiB
			end, limit := len(out)+size, -1
			if size < whole {
				end, limit = limit, end
			}
			var marker bool
			out, marker, err = s.decode(&r, out, base, end, max(dictSize, minDictCap), limit)
			if err == nil && marker {
				err = errorf(ErrCorrupt, "LZMA end marker in an LZMA2 chunk")
			}
		}
		if err == nil && (r.pos != csize || r.code != 0) {
			err = errorf(ErrCorrupt, "LZMA2 chunk of %d bytes ends after %d", csize, r.pos)
		}
		if err != nil {
			if err == ErrTruncated && pos+csize < len(in) {
				// The chunk takes more than it declares. Without more input,
				// liblzma cannot tell that from a stream that is cut off.
				err = errorf(ErrCorrupt, "LZMA2 chunk ends early")
			}
			return out, 0, err
		}
		pos += csize
	}
	if sz.known >= 0 && int64(len(out)-start) != sz.known {
		return out, 0, errorf(ErrCorrupt, "uncompressed size %d does not match the declared %d", len(out)-start, sz.known)
	}
	return out, pos, nil
}

// lzmaProps converts and validates lc/lp/pb.
func lzmaProps(o lzmaOptions) (lzma.Properties, error) {
	if o.lc > 4 || o.lp > 4 || o.lc+o.lp > 4 || o.pb > 4 {
		return lzma.Properties{}, errorf(ErrUnsupported, "invalid lc/lp/pb (%d/%d/%d)", o.lc, o.lp, o.pb)
	}
	return lzma.Properties{LC: int(o.lc), LP: int(o.lp), PB: int(o.pb)}, nil
}

// decodeLZMA1 decodes a headerless LZMA1 stream from the start of in,
// appending to out. size < 0 means unknown (an end marker is required);
// otherwise the stream ends after size bytes (an end marker may follow).
// It returns the number of input bytes consumed.
func decodeLZMA1(out, in []byte, o lzmaOptions, size int64, maxBytes int) (res []byte, n int, err error) {
	if _, err := lzmaProps(o); err != nil {
		return out, 0, err
	}
	if o.dictSize > MaxDictSize {
		return out, 0, errorf(ErrMemLimit, "LZMA dictionary size %d exceeds %d", o.dictSize, uint32(MaxDictSize))
	}
	var r rangeDecoder
	if err := r.init(in); err != nil {
		return out, 0, err
	}
	start := len(out)
	out, left := room(out, sizes{known: size, hint: -1}, len(in), maxBytes)
	s := lzmaStates.Get().(*lzmaState)
	defer lzmaStates.Put(s)
	s.setProps(o.lc, o.lp, o.pb)
	s.reset()
	dict := max(o.dictSize, minDictCap)
	// If the declared size exceeds the limit, decode up to the limit: the data
	// may be corrupt before.
	end := -1
	if size >= 0 && (left < 0 || size <= int64(left)) && size <= int64(math.MaxInt-start) {
		end = start + int(size)
	}
	out, marker, err := s.decode(&r, out, start, end, dict, maxBytes)
	if err == nil && !marker && r.code != 0 {
		// Only the end marker may follow.
		var more []byte
		more, marker, err = s.decode(&r, out, start, -1, dict, len(out))
		switch {
		case errors.Is(err, ErrOutputLimit):
			err = errGoesOn
		case err == nil && len(more) != len(out):
			err = errGoesOn
		}
	}
	if err == nil && marker && r.code != 0 {
		err = errorf(ErrCorrupt, "data after the LZMA end marker")
	}
	if err != nil {
		return out, 0, err
	}
	if size >= 0 && int64(len(out)-start) != size {
		return out, 0, errorf(ErrCorrupt, "uncompressed size %d does not match the declared %d", len(out)-start, size)
	}
	return out, r.pos, nil
}

// errGoesOn is returned when data follows where a stream should end.
var errGoesOn = errorf(ErrCorrupt, "data beyond the declared size")

// encodeDictCap returns the dictionary capacity for the encoder: the
// requested size shrunk to the input size (matches can never reach further
// back than the start of the input), but at least 4 KiB.
func encodeDictCap(requested uint32, n int) int {
	c := int64(requested)
	if int64(n) < c {
		c = int64(n)
	}
	if c < minDictCap {
		c = minDictCap
	}
	return int(c)
}

// encodeLZMA2 appends an LZMA2 chunk sequence (with end marker) to out and
// returns the dictionary size the decoder needs.
func encodeLZMA2(out, data []byte, o lzmaOptions) ([]byte, uint32, error) {
	props, err := lzmaProps(o)
	if err != nil {
		return out, 0, err
	}
	dictCap := encodeDictCap(o.dictSize, len(data))
	buf := bytes.NewBuffer(out)
	// When a chunk turns out incompressible, Writer2 re-reads its input
	// (up to ~64 KiB) from the encoder's ring buffer, which holds
	// DictCap+BufSize bytes; with small dictionaries the default 4 KiB
	// BufSize is too small for that ("insufficient space"). BufSize does
	// not affect match distances, which stay within DictCap.
	cfg := lzma.Writer2Config{Properties: &props, DictCap: dictCap, BufSize: lzma2BufSize, Matcher: lzma.HashTable4}
	w, err := cfg.NewWriter2(buf)
	if err != nil {
		return out, 0, errorf(ErrUnsupported, "%v", err)
	}
	if _, err = w.Write(data); err != nil {
		return out, 0, err
	}
	if err = w.Close(); err != nil {
		return out, 0, err
	}
	return buf.Bytes(), uint32(dictCap), nil
}

// roundDictSize rounds up to the next 2^n or 2^n + 2^(n-1), as liblzma
// does for the .lzma header and as the LZMA2 property byte requires.
func roundDictSize(d uint32) uint32 {
	x := d - 1
	x |= x >> 2
	x |= x >> 3
	x |= x >> 4
	x |= x >> 8
	x |= x >> 16
	if x != 0xFFFFFFFF {
		x++
	}
	return x
}

// encodeLZMA1 returns an LZMA1 stream with end marker; with header it is a
// complete .lzma file (unknown size in the header, as liblzma writes).
func encodeLZMA1(data []byte, o lzmaOptions, header bool) ([]byte, error) {
	props, err := lzmaProps(o)
	if err != nil {
		return nil, err
	}
	dictCap := encodeDictCap(o.dictSize, len(data))
	var buf bytes.Buffer
	buf.Grow(len(data)/2 + 64)
	w, err := lzma.WriterConfig{Properties: &props, DictCap: dictCap, Matcher: lzma.HashTable4, EOSMarker: true}.NewWriter(&buf)
	if err != nil {
		return nil, errorf(ErrUnsupported, "%v", err)
	}
	if _, err = w.Write(data); err != nil {
		return nil, err
	}
	if err = w.Close(); err != nil {
		return nil, err
	}
	b := buf.Bytes()
	if !header {
		return b[lzma.HeaderLen:], nil
	}
	binary.LittleEndian.PutUint32(b[1:5], roundDictSize(uint32(dictCap)))
	binary.LittleEndian.PutUint64(b[5:13], ^uint64(0))
	return b, nil
}

// pickyDictSize is liblzma's .lzma auto-detection test: the dictionary
// size must be 2^n or 2^n + 2^(n-1). (Like liblzma's, it also accepts 0,
// through unsigned wrap-around.)
func pickyDictSize(d uint32) bool {
	x := d - 1
	x |= x >> 2
	x |= x >> 3
	x |= x >> 4
	x |= x >> 8
	x |= x >> 16
	return x+1 == d
}

func encodeAlone(data []byte, o lzmaOptions) ([]byte, error) {
	return encodeLZMA1(data, o, true)
}

// decodeAlone decodes one .lzma stream from the start of in. picky applies
// the extra header sanity checks liblzma uses when auto-detecting the format.
func decodeAlone(out, in []byte, picky bool, maxBytes int) ([]byte, int, error) {
	// Header fields are validated as soon as they are available, like
	// liblzma, so that trailing garbage is classified like Python does.
	if len(in) < 1 {
		return out, 0, ErrTruncated
	}
	p := in[0]
	if p > (4*5+4)*9+8 {
		return out, 0, errorf(ErrFormat, ".lzma properties byte 0x%02x", p)
	}
	o := lzmaOptions{pb: uint32(p) / 45, lp: uint32(p) % 45 / 9, lc: uint32(p) % 9}
	if o.lc+o.lp > 4 {
		return out, 0, errorf(ErrFormat, ".lzma properties byte 0x%02x (lc+lp > 4)", p)
	}
	if len(in) < 5 {
		return out, 0, ErrTruncated
	}
	o.dictSize = binary.LittleEndian.Uint32(in[1:5])
	if picky && o.dictSize != 0xFFFFFFFF && !pickyDictSize(o.dictSize) {
		return out, 0, errorf(ErrFormat, ".lzma dictionary size %d", o.dictSize)
	}
	if len(in) < 13 {
		return out, 0, ErrTruncated
	}
	size := int64(-1)
	if s := binary.LittleEndian.Uint64(in[5:13]); s != ^uint64(0) {
		if picky && s >= 1<<38 {
			return out, 0, errorf(ErrFormat, ".lzma uncompressed size %d", s)
		}
		if s >= 1<<62 {
			return out, 0, errorf(ErrUnsupported, ".lzma uncompressed size %d", s)
		}
		size = int64(s)
	}
	if o.dictSize > MaxDictSize {
		return out, 0, errorf(ErrMemLimit, ".lzma dictionary size %d exceeds %d", o.dictSize, uint32(MaxDictSize))
	}
	out, n, err := decodeLZMA1(out, in[13:], o, size, maxBytes)
	if err != nil {
		return out, 0, err
	}
	return out, 13 + n, nil
}

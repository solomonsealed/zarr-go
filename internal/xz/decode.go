package xz

import (
	"encoding/binary"
	"math/bits"
	"slices"
)

// The LZMA and LZMA2 decoders. They read from a slice and append to a slice,
// and find matches in that output, so that they need no dictionary of their
// own and no work space but the probabilities.

const (
	numStates     = 12
	firstMatched  = 7 // the first state that follows a match
	minMatchLen   = 2
	maxMatchLen   = 273
	probInit      = 1 << 10
	probBits      = 11
	moveBits      = 5
	rangeTop      = 1 << 24
	endMarkerDist = 1<<32 - 1
)

type lengthProbs struct {
	choice, choice2 uint16
	short           [32][8]uint16 // 2 to 9, then 10 to 17, by position state
	high            [256]uint16   // 18 to 273
}

// lzmaState is what an LZMA2 chunk can take over from the one before it.
type lzmaState struct {
	isMatch     [numStates][16]uint16
	isRep       [numStates]uint16
	isRep0      [numStates]uint16
	isRep1      [numStates]uint16
	isRep2      [numStates]uint16
	isRep0Long  [numStates][16]uint16
	slot        [4][64]uint16
	special     [128]uint16 // slots 4 to 13, from the lowest distance less the slot
	align       [16]uint16
	length, rep lengthProbs
	literal     [0x300 << 4]uint16 // lc+lp is at most 4

	lc     uint32
	lpMask uint32
	pbMask uint32
	state  uint32
	reps   [4]uint32
}

// reset sets every probability to one half and forgets the recent distances.
func (s *lzmaState) reset() {
	fill := func(p []uint16) {
		for i := range p {
			p[i] = probInit
		}
	}
	for i := range s.isMatch {
		fill(s.isMatch[i][:])
		fill(s.isRep0Long[i][:])
	}
	fill(s.isRep[:])
	fill(s.isRep0[:])
	fill(s.isRep1[:])
	fill(s.isRep2[:])
	for i := range s.slot {
		fill(s.slot[i][:])
	}
	fill(s.special[:])
	fill(s.align[:])
	for _, l := range []*lengthProbs{&s.length, &s.rep} {
		l.choice, l.choice2 = probInit, probInit
		for i := range l.short {
			fill(l.short[i][:])
		}
		fill(l.high[:])
	}
	fill(s.literal[:min(0x300*uint64(s.lpMask+1)<<s.lc, uint64(len(s.literal)))])
	s.state = 0
	s.reps = [4]uint32{}
}

func (s *lzmaState) setProps(lc, lp, pb uint32) {
	s.lc, s.lpMask, s.pbMask = lc, 1<<lp-1, 1<<pb-1
}

// rangeDecoder reads bits coded with adaptive probabilities. It goes on with
// zeros after the end of in: pos is then larger than len(in), which decode
// checks once per symbol. Its functions take and return the changing fields
// by value, which keeps them in registers.
type rangeDecoder struct {
	in        []byte
	pos       int
	rng, code uint32
}

func (r *rangeDecoder) init(in []byte) error {
	if len(in) > 0 && in[0] != 0 {
		return errorf(ErrCorrupt, "invalid LZMA range coder start")
	}
	if len(in) < 5 {
		return ErrTruncated
	}
	*r = rangeDecoder{in: in, pos: 5, rng: 1<<32 - 1, code: binary.BigEndian.Uint32(in[1:])}
	if r.code == r.rng {
		return errorf(ErrCorrupt, "invalid LZMA range coder start")
	}
	return nil
}

func normalize(in []byte, pos int, rng, code uint32) (int, uint32, uint32) {
	if rng < rangeTop {
		rng <<= 8
		code <<= 8
		if pos < len(in) {
			code |= uint32(in[pos])
		}
		pos++
	}
	return pos, rng, code
}

// readBit reads one bit.
func readBit(p *uint16, in []byte, pos int, rng, code uint32) (_ int, _, _, bit uint32) {
	pos, rng, code = normalize(in, pos, rng, code)
	v := uint32(*p)
	bound := rng >> probBits * v
	if code < bound {
		*p = uint16(v + (1<<probBits-v)>>moveBits)
		return pos, bound, code, 0
	}
	*p = uint16(v - v>>moveBits)
	return pos, rng - bound, code - bound, 1
}

// readTree reads the bits of a symbol from the most significant one on, as
// many as len(probs), a power of two, has. The symbol starts with a one bit.
//
// These bits are hard to predict, so there is no branch on them: zero is all
// ones if the bit is 0, else 0.
func readTree(probs []uint16, in []byte, pos int, rng, code uint32) (_ int, _, _, symbol uint32) {
	symbol = 1
	for int(symbol) < len(probs) {
		if rng < rangeTop {
			rng <<= 8
			code <<= 8
			if pos < len(in) {
				code |= uint32(in[pos])
			}
			pos++
		}
		p := &probs[symbol]
		v := uint32(*p)
		bound := rng >> probBits * v
		diff, borrow := bits.Sub64(uint64(code), uint64(bound), 0)
		zero := uint32(-borrow)
		rng -= bound
		rng += (bound - rng) & zero
		code = uint32(diff) + bound&zero
		*p = uint16(int32(v) - (int32(v)+int32(zero&probRound))>>moveBits)
		symbol = symbol<<1 + 1 + zero
	}
	return pos, rng, code, symbol
}

// probRound makes the change of a probability round as the reference does if
// the bit is 0: p - (p+probRound)>>5 is p + (2048-p)>>5.
const probRound = 1<<32 + 1<<moveBits - 1 - 1<<probBits

// readMatched reads a literal after a match. match is the byte that follows
// the source of the match: as long as the bits agree with it, they have
// probabilities of their own.
func readMatched(probs *[0x300]uint16, match uint32, in []byte, pos int, rng, code uint32) (_ int, _, _, symbol uint32) {
	symbol = 1
	offset := uint32(0x100)
	for symbol < 0x100 {
		if rng < rangeTop {
			rng <<= 8
			code <<= 8
			if pos < len(in) {
				code |= uint32(in[pos])
			}
			pos++
		}
		match <<= 1
		want := match & offset
		i := offset + want + symbol
		if i >= 0x300 {
			break // cannot happen: want is at most offset, and both are 0 or 0x100
		}
		p := &probs[i]
		v := uint32(*p)
		bound := rng >> probBits * v
		diff, borrow := bits.Sub64(uint64(code), uint64(bound), 0)
		zero := uint32(-borrow)
		rng -= bound
		rng += (bound - rng) & zero
		code = uint32(diff) + bound&zero
		*p = uint16(int32(v) - (int32(v)+int32(zero&probRound))>>moveBits)
		symbol = symbol<<1 + 1 + zero
		offset &= want ^ zero
	}
	return pos, rng, code, symbol
}

func readLength(l *lengthProbs, posState uint32, in []byte, pos int, rng, code uint32) (_ int, _, _ uint32, length int) {
	var b uint32
	if pos, rng, code, b = readBit(&l.choice, in, pos, rng, code); b == 0 {
		pos, rng, code, b = readTree(l.short[posState&15][:], in, pos, rng, code)
		return pos, rng, code, minMatchLen + int(b) - 8
	}
	if pos, rng, code, b = readBit(&l.choice2, in, pos, rng, code); b == 0 {
		pos, rng, code, b = readTree(l.short[16+posState&15][:], in, pos, rng, code)
		return pos, rng, code, minMatchLen + 8 + int(b) - 8
	}
	pos, rng, code, b = readTree(l.high[:], in, pos, rng, code)
	return pos, rng, code, minMatchLen + 16 + int(b) - 256
}

// readDistance reads the distance of a match less one.
func readDistance(s *lzmaState, length int, in []byte, pos int, rng, code uint32) (_ int, _, _, dist uint32) {
	pos, rng, code, slot := readTree(s.slot[min(length-minMatchLen, 3)][:], in, pos, rng, code)
	slot -= 64
	if slot < 4 {
		return pos, rng, code, slot
	}
	n := slot>>1 - 1
	dist = (2 | slot&1) << n
	probs := s.align[:]
	low := n // bits that come last, the lowest first, with probabilities
	if slot < 14 {
		probs = s.special[dist-slot:]
	} else {
		// The bits between have even odds.
		low = 4
		x := uint32(0)
		for range n - 4 {
			pos, rng, code = normalize(in, pos, rng, code)
			rng >>= 1
			code -= rng
			zero := uint32(int32(code) >> 31) // all ones if the bit is 0
			code += rng & zero
			x = x<<1 + 1 + zero
		}
		dist |= x << 4
	}
	m := uint32(1)
	for i := range low {
		var b uint32
		pos, rng, code, b = readBit(&probs[m], in, pos, rng, code)
		m = m<<1 | b
		dist |= b << i
	}
	return pos, rng, code, dist
}

// Where a symbol leads: a literal from each state, and matches, repeated
// matches and single repeated bytes from states that follow a literal or not.
var (
	afterLiteral = [numStates]uint8{0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5}
	afterMatch   = [2]uint32{7, 10}
	afterRep     = [2]uint32{8, 11}
	afterShort   = [2]uint32{9, 11}
)

// decode appends symbols to out until it holds end bytes, or until the end
// marker, which it reports. The dictionary is out[base:], of which matches
// reach dictSize bytes back. A negative end means that only the marker ends
// the data; more than maxLen bytes are then an error unless it is negative.
func (s *lzmaState) decode(r *rangeDecoder, out []byte, base, end int, dictSize uint32, maxLen int) ([]byte, bool, error) {
	limit := end
	if end < 0 {
		limit = maxLen
	}
	in, pos, rng, code := r.in, r.pos, r.rng, r.code
	state, reps := s.state, s.reps
	op, buf := len(out), out[:cap(out)]
	if limit >= 0 && len(buf) > limit {
		buf = buf[:limit]
	}
	marker := false
	for op != end {
		if len(buf)-op < maxMatchLen && len(buf) != limit {
			more := len(buf)/2 + 4096
			if limit >= 0 {
				more = min(more, limit-len(buf))
			}
			buf = slices.Grow(buf, more)
			buf = buf[:cap(buf)]
			if limit >= 0 && len(buf) > limit {
				buf = buf[:limit]
			}
		}
		if pos > len(in) {
			return out, false, ErrTruncated
		}
		posState := uint32(op-base) & s.pbMask & 15
		state %= numStates
		var bit uint32
		pos, rng, code, bit = readBit(&s.isMatch[state][posState], in, pos, rng, code)
		if bit == 0 {
			i := uint32(op-base) & s.lpMask << s.lc
			if op > base {
				i += uint32(buf[op-1]) >> (8 - s.lc)
			}
			probs := (*[0x300]uint16)(s.literal[0x300*i:])
			var c uint32
			if state >= firstMatched {
				if uint64(reps[0]) >= uint64(op-base) {
					return out, false, errorf(ErrCorrupt, "distance out of range")
				}
				pos, rng, code, c = readMatched(probs, uint32(buf[op-1-int(reps[0])]), in, pos, rng, code)
			} else {
				pos, rng, code, c = readTree(probs[:256], in, pos, rng, code)
			}
			state = uint32(afterLiteral[state])
			if op >= len(buf) {
				return out, false, tooLong(end, pos > len(in))
			}
			buf[op] = byte(c)
			op++
			continue
		}
		var length int
		follows := 0 // whether the symbol before was a match
		if state >= firstMatched {
			follows = 1
		}
		if pos, rng, code, bit = readBit(&s.isRep[state], in, pos, rng, code); bit == 0 {
			reps[3], reps[2], reps[1] = reps[2], reps[1], reps[0]
			pos, rng, code, length = readLength(&s.length, posState, in, pos, rng, code)
			pos, rng, code, reps[0] = readDistance(s, length, in, pos, rng, code)
			state = afterMatch[follows]
			if reps[0] == endMarkerDist {
				marker = true
				break
			}
		} else {
			if pos, rng, code, bit = readBit(&s.isRep0[state], in, pos, rng, code); bit == 0 {
				if pos, rng, code, bit = readBit(&s.isRep0Long[state][posState], in, pos, rng, code); bit == 0 {
					length = 1
				}
			} else {
				if pos, rng, code, bit = readBit(&s.isRep1[state], in, pos, rng, code); bit == 0 {
					reps[1], reps[0] = reps[0], reps[1]
				} else if pos, rng, code, bit = readBit(&s.isRep2[state], in, pos, rng, code); bit == 0 {
					reps[2], reps[1], reps[0] = reps[1], reps[0], reps[2]
				} else {
					reps[3], reps[2], reps[1], reps[0] = reps[2], reps[1], reps[0], reps[3]
				}
			}
			if length == 1 {
				state = afterShort[follows]
			} else {
				pos, rng, code, length = readLength(&s.rep, posState, in, pos, rng, code)
				state = afterRep[follows]
			}
		}
		if pos > len(in) {
			return out, false, ErrTruncated
		}
		dist := uint64(reps[0])
		if dist >= uint64(op-base) || dist >= uint64(dictSize) {
			return out, false, errorf(ErrCorrupt, "distance out of range")
		}
		if length > len(buf)-op {
			return out, false, tooLong(end, false)
		}
		from := op - 1 - int(dist)
		if dist >= 7 && length <= 32 && len(buf)-op >= 40 {
			// Without calling memmove. What is copied too much is written
			// again later.
			for i := 0; i < length; i += 8 {
				*(*[8]byte)(buf[op+i:]) = *(*[8]byte)(buf[from+i:])
			}
			op += length
			continue
		}
		for stop := op + length; op < stop; {
			op += copy(buf[op:stop], buf[from:op])
		}
	}
	pos, rng, code = normalize(in, pos, rng, code)
	if pos > len(in) {
		return out, false, ErrTruncated
	}
	r.pos, r.rng, r.code = pos, rng, code
	s.state, s.reps = state, reps
	return buf[:op], marker, nil
}

// tooLong is the error for a symbol that does not fit the output.
func tooLong(end int, truncated bool) error {
	switch {
	case truncated:
		return ErrTruncated
	case end < 0:
		return ErrOutputLimit
	}
	return errorf(ErrCorrupt, "uncompressed data exceeds the declared size")
}

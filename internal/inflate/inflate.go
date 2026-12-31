// Package inflate decodes DEFLATE data (RFC 1951) and its gzip (RFC 1952) and
// zlib (RFC 1950) containers from one slice to another.
//
// It takes the same data as compress/flate, compress/gzip and compress/zlib,
// refuses the same and returns their errors. It is faster because the whole
// input and output are in memory: it takes the input eight bytes at a time,
// and the output is the window that matches refer to, so nothing is copied
// twice.
package inflate

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"encoding/binary"
	"errors"
	"hash/adler32"
	"hash/crc32"
	"io"
	"math"
	"math/bits"
	"sync"
)

// ErrTooLong is returned for data that decodes to more than the limit.
var ErrTooLong = errors.New("data exceeds the output limit")

// Gzip appends to out the data of all gzip members in in, until out has limit
// bytes (no limit if negative).
func Gzip(out, in []byte, limit int) ([]byte, error) {
	if len(in) == 0 {
		return nil, io.EOF
	}
	for len(in) > 0 {
		n, err := gzipHeader(in)
		if err != nil {
			return nil, err
		}
		start := len(out)
		var used int
		if out, used, err = Inflate(out, in[n:], limit); err != nil {
			return nil, err
		}
		if in = in[n+used:]; len(in) < 8 {
			return nil, io.ErrUnexpectedEOF
		}
		if binary.LittleEndian.Uint32(in) != crc32.ChecksumIEEE(out[start:]) || binary.LittleEndian.Uint32(in[4:]) != uint32(len(out)-start) {
			return nil, gzip.ErrChecksum
		}
		in = in[8:]
	}
	return out, nil
}

// gzipHeader returns the length of the member header that in starts with.
func gzipHeader(in []byte) (int, error) {
	if len(in) < 10 {
		return 0, io.ErrUnexpectedEOF
	}
	if in[0] != 0x1f || in[1] != 0x8b || in[2] != 8 {
		return 0, gzip.ErrHeader
	}
	flags, n := in[3], 10
	if flags&4 != 0 { // an extra field
		if len(in) < n+2 {
			return 0, io.ErrUnexpectedEOF
		}
		if n += 2 + int(binary.LittleEndian.Uint16(in[n:])); n > len(in) {
			return 0, io.ErrUnexpectedEOF
		}
	}
	for _, flag := range [2]byte{8, 16} { // a name, a comment
		if flags&flag == 0 {
			continue
		}
		const most = 512 // for compress/gzip, with the zero byte at the end
		s := in[n:min(n+most, len(in))]
		i := bytes.IndexByte(s, 0)
		if i < 0 && len(s) < most {
			return 0, io.ErrUnexpectedEOF
		} else if i < 0 {
			return 0, gzip.ErrHeader
		}
		n += i + 1
	}
	if flags&2 != 0 { // a checksum of the header
		if len(in) < n+2 {
			return 0, io.ErrUnexpectedEOF
		}
		if binary.LittleEndian.Uint16(in[n:]) != uint16(crc32.ChecksumIEEE(in[:n])) {
			return 0, gzip.ErrHeader
		}
		n += 2
	}
	return n, nil
}

// Zlib appends to out the data of the zlib stream that in starts with, until
// out has limit bytes (no limit if negative). It ignores what follows the
// stream.
func Zlib(out, in []byte, limit int) ([]byte, error) {
	if len(in) < 2 {
		return nil, io.ErrUnexpectedEOF
	}
	h := binary.BigEndian.Uint16(in)
	if h>>8&15 != 8 || h>>12 > 7 || h%31 != 0 {
		return nil, zlib.ErrHeader
	}
	in = in[2:]
	if h&0x20 != 0 { // a preset dictionary, which can only be the empty one
		if len(in) < 4 {
			return nil, io.ErrUnexpectedEOF
		}
		if binary.BigEndian.Uint32(in) != adler32.Checksum(nil) {
			return nil, zlib.ErrDictionary
		}
		in = in[4:]
	}
	start := len(out)
	out, used, err := Inflate(out, in, limit)
	if err != nil {
		return nil, err
	}
	if in = in[used:]; len(in) < 4 {
		return nil, io.ErrUnexpectedEOF
	}
	if binary.BigEndian.Uint32(in) != adler32.Checksum(out[start:]) {
		return nil, zlib.ErrChecksum
	}
	return out, nil
}

// Entries of the decoding tables. The low byte is how many bits the code and
// the extra bits behind it take, the next four bits are how many of these are
// the code. The upper half is a literal, the base of a length or distance, or
// where a second table starts, for which the four bits are its index bits.
const (
	isLiteral = 1 << 15
	isSpecial = 1 << 14 // any of the following, or a code without a meaning
	isEnd     = 1 << 13 // the end of the block
	isTable   = 1 << 12 // a second table
)

const (
	maxCodeBits = 15
	maxMatch    = 258

	// Longer codes than these need a second lookup.
	litBits  = 11
	distBits = 8
	preBits  = 7

	// The most entries that codes of up to 15 bits for 288 and 32 symbols
	// need, second tables included (examples/enough.c of zlib).
	litEntries  = 2342
	distEntries = 402
)

// tables decode the literals and lengths and the distances of a block.
type tables struct {
	lit  [litEntries]uint32
	dist [distEntries]uint32
}

// Entries of all symbols without the bits of their codes, by symbol.
var litSymbols, distSymbols, preSymbols = symbols()

func symbols() (lit [288]uint32, dist [32]uint32, pre [19]uint32) {
	for i := range 256 {
		lit[i] = uint32(i)<<16 | isLiteral
	}
	lit[256] = isSpecial | isEnd
	base := uint32(3)
	for i := range 28 {
		extra := max(0, i/4-1)
		lit[257+i] = base<<16 | uint32(extra)
		base += 1 << extra
	}
	lit[285] = maxMatch << 16
	lit[286], lit[287] = isSpecial, isSpecial
	base = 1
	for i := range 30 {
		extra := max(0, i/2-1)
		dist[i] = base<<16 | uint32(extra)
		base += 1 << extra
	}
	dist[30], dist[31] = isSpecial, isSpecial
	for i := range pre {
		pre[i] = uint32(i) << 16
	}
	return lit, dist, pre
}

// build fills table for the canonical Huffman code with the given lengths, of
// which the first 1<<tableBits entries are indexed by the next bits of the
// input. It reports false if the lengths are no complete code. As for zlib,
// one code of one bit or none at all will do; the bits without a code are
// then an error once they occur.
func build(table []uint32, tableBits int, lengths []uint8, symbols []uint32) bool {
	var count, next [maxCodeBits + 2]int
	for _, l := range lengths {
		count[l]++
	}
	codes := len(lengths) - count[0]
	left := 1 // how many codes of l bits are free
	for l := 1; l <= maxCodeBits; l++ {
		if left = left<<1 - count[l]; left < 0 {
			return false
		}
		next[l+1] = next[l] + count[l]
	}
	if left > 0 {
		if codes > 1 || codes == 1 && count[1] == 0 {
			return false
		}
		for i := range table[:1<<tableBits] {
			table[i] = isSpecial | 1
		}
	}
	// The symbols in the order of their codes: by length, then by value.
	var sorted [288]uint16
	for symbol, l := range lengths {
		if l != 0 {
			sorted[next[l]] = uint16(symbol)
			next[l]++
		}
	}
	free := 1 << tableBits // where the next second table starts
	prefix, second, secondBits := -1, 0, 0
	code, length := 0, 1
	for _, symbol := range sorted[:codes] {
		for count[length] == 0 {
			length++
			code <<= 1
		}
		// The first bit of a code is the lowest of the index.
		index := int(bits.Reverse16(uint16(code)) >> (16 - length))
		entry := symbols[symbol]
		if length <= tableBits {
			entry += uint32(length)<<8 | uint32(length)
			for ; index < 1<<tableBits; index += 1 << length {
				table[index] = entry
			}
		} else {
			if p := index & (1<<tableBits - 1); p != prefix {
				// A second table for the codes that start with these bits,
				// indexed by as many further ones as the longest of them has.
				prefix, second, secondBits = p, free, length-tableBits
				for room := 1<<secondBits - count[length]; room > 0; {
					secondBits++
					room = room<<1 - count[tableBits+secondBits]
				}
				free += 1 << secondBits
				table[p] = uint32(second)<<16 | isSpecial | isTable | uint32(secondBits)<<8 | uint32(tableBits)
			}
			rest := length - tableBits
			entry += uint32(rest)<<8 | uint32(rest)
			for index >>= tableBits; index < 1<<secondBits; index += 1 << rest {
				table[second+index] = entry
			}
		}
		count[length]--
		code++
	}
	return true
}

// fixedTables returns the tables of the blocks that bring none.
var fixedTables = sync.OnceValue(func() *tables {
	var lit [288]uint8
	for i := range lit {
		switch {
		case i < 144:
			lit[i] = 8
		case i < 256:
			lit[i] = 9
		case i < 280:
			lit[i] = 7
		default:
			lit[i] = 8
		}
	}
	t := new(tables)
	build(t.lit[:], litBits, lit[:], litSymbols[:])
	build(t.dist[:], distBits, bytes.Repeat([]uint8{5}, 32), distSymbols[:])
	return t
})

type decoder struct {
	in   []byte
	pos  int    // of the next byte of in that bits does not have
	bits uint64 // the next bits of in, the first one lowest
	n    uint   // how many of them are valid

	out   []byte // as long as there is room
	op    int    // the end of the output so far
	base  int    // the start of the output of this stream
	limit int    // of op, or negative

	tables tables
}

// Inflate appends to out the data of the DEFLATE stream that in starts with,
// until out has limit bytes (no limit if negative). It returns the length of
// the stream too.
func Inflate(out, in []byte, limit int) ([]byte, int, error) {
	d := decoder{in: in, out: out[:cap(out)], op: len(out), base: len(out), limit: limit}
	if limit >= 0 && len(d.out) > limit {
		d.out = d.out[:max(limit, d.op)]
	}
	for last := false; !last; {
		d.refill()
		last = d.take(1) != 0
		var err error
		switch d.take(2) {
		case 0:
			err = d.stored()
		case 1:
			err = d.block(fixedTables())
		case 2:
			if err = d.readTables(); err == nil {
				err = d.block(&d.tables)
			}
		default:
			err = d.corrupt()
		}
		if err != ErrTooLong && d.overrun() {
			err = io.ErrUnexpectedEOF
		}
		if err != nil {
			return nil, 0, err
		}
	}
	d.align()
	return d.out[:d.op], d.pos, nil
}

// refill makes at least 56 bits valid. Those after the end of in are zeros.
func (d *decoder) refill() {
	if d.pos+8 <= len(d.in) {
		// Bits that are not valid yet are right already or zero.
		d.bits |= binary.LittleEndian.Uint64(d.in[d.pos:]) << (d.n & 63)
		d.pos += int(63-d.n) >> 3
		d.n |= 56
		return
	}
	for d.n <= 56 {
		if d.pos < len(d.in) {
			d.bits |= uint64(d.in[d.pos]) << d.n
		}
		d.pos++
		d.n += 8
	}
}

func (d *decoder) take(n uint) uint32 {
	v := uint32(d.bits & (1<<n - 1))
	d.bits >>= n
	d.n -= n
	return v
}

// used returns how many bytes of in were taken, the last one maybe in part.
func (d *decoder) used() int { return d.pos - int(d.n>>3) }

// overrun reports whether bits after the end of in were taken.
func (d *decoder) overrun() bool { return d.used() > len(d.in) }

// align drops what is left of the byte that was taken in part.
func (d *decoder) align() { d.pos, d.bits, d.n = d.used(), 0, 0 }

func (d *decoder) corrupt() error { return flate.CorruptInputError(d.used()) }

// grow makes room for more output, if the limit allows any.
func (d *decoder) grow() {
	var size int
	if d.op == d.base {
		// Mostly the limit is the exact size of a chunk. If it is much more
		// than data of this length usually holds, it may be only a limit.
		size = d.op + 2*len(d.in)
		if d.limit >= 0 && d.limit/32 <= len(d.in) {
			size = d.limit
		}
	} else {
		// The rest probably expands as much as the part before it, but few
		// bytes must not allocate far more than they decode to.
		done := float64(d.op - d.base)
		size = d.base + int(min(1.25*done/float64(d.used())*float64(len(d.in)), 8*done, math.MaxInt32/2))
	}
	size = max(size, 2*len(d.out), d.op+32<<10)
	if d.limit >= 0 && d.limit/2 <= size {
		size = d.limit
	}
	if size > len(d.out) {
		out := make([]byte, size)
		copy(out, d.out[:d.op])
		d.out = out
	}
}

// stored copies a block that is not compressed.
func (d *decoder) stored() error {
	d.align()
	if len(d.in)-d.pos < 4 {
		return io.ErrUnexpectedEOF
	}
	n := int(binary.LittleEndian.Uint16(d.in[d.pos:]))
	if n^0xffff != int(binary.LittleEndian.Uint16(d.in[d.pos+2:])) {
		return d.corrupt()
	}
	d.pos += 4
	data := d.in[d.pos:min(d.pos+n, len(d.in))]
	for len(data) > len(d.out)-d.op {
		room := len(d.out)
		if d.grow(); len(d.out) == room {
			return ErrTooLong
		}
	}
	copy(d.out[d.op:], data)
	d.op += len(data)
	d.pos += len(data)
	if len(data) < n {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// preOrder is the order in which a block lists the lengths of the codes that
// its code lengths are written in.
var preOrder = [19]uint8{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}

// readTables reads the codes of a block and builds the tables for them.
func (d *decoder) readTables() error {
	nlit, ndist, npre := int(d.take(5))+257, int(d.take(5))+1, int(d.take(4))+4
	if nlit > 286 || ndist > 30 {
		return d.corrupt()
	}
	var pre [19]uint8
	for i, symbol := range preOrder[:npre] {
		if i&15 == 0 {
			d.refill()
		}
		pre[symbol] = uint8(d.take(3))
	}
	var preTable [1 << preBits]uint32
	if !build(preTable[:], preBits, pre[:], preSymbols[:]) {
		return d.corrupt()
	}
	var lengths [286 + 30]uint8
	for i := 0; i < nlit+ndist; {
		d.refill()
		e := preTable[d.bits&(1<<preBits-1)]
		d.take(uint(e & 0xff))
		if e&isSpecial != 0 {
			return d.corrupt()
		}
		var length uint8
		n := 1
		switch symbol := e >> 16; symbol {
		case 16:
			if i == 0 {
				return d.corrupt()
			}
			length, n = lengths[i-1], 3+int(d.take(2))
		case 17:
			n = 3 + int(d.take(3))
		case 18:
			n = 11 + int(d.take(7))
		default:
			length = uint8(symbol)
		}
		if n > nlit+ndist-i {
			return d.corrupt()
		}
		for ; n > 0; n-- {
			lengths[i] = length
			i++
		}
	}
	if !build(d.tables.lit[:], litBits, lengths[:nlit], litSymbols[:]) ||
		!build(d.tables.dist[:], distBits, lengths[nlit:nlit+ndist], distSymbols[:]) {
		return d.corrupt()
	}
	return nil
}

// block decodes the symbols of a block.
func (d *decoder) block(t *tables) error {
	for {
		if done, err := d.fast(t); done {
			return err
		}
		// One symbol close to the end of the input or of the room.
		if len(d.out)-d.op < margin && len(d.out) != d.limit {
			d.grow()
		}
		e, v := d.symbol(t.lit[:], litBits)
		if e&isLiteral != 0 {
			if d.overrun() {
				return io.ErrUnexpectedEOF
			}
			if d.op == len(d.out) {
				return ErrTooLong
			}
			d.out[d.op] = byte(v)
			d.op++
			continue
		}
		if e&isEnd != 0 {
			return nil
		} else if e&isSpecial != 0 {
			return d.corrupt()
		}
		length := v
		e, dist := d.symbol(t.dist[:], distBits)
		if d.overrun() {
			return io.ErrUnexpectedEOF
		}
		if e&isSpecial != 0 || dist > d.op-d.base {
			return d.corrupt()
		}
		if length > len(d.out)-d.op {
			return ErrTooLong
		}
		end := d.op + length
		if end+16 <= len(d.out) {
			copyMatch(d.out, d.op, dist, length)
			d.op = end
		}
		for d.op < end {
			d.op += copy(d.out[d.op:end], d.out[d.op-dist:d.op])
		}
	}
}

// symbol reads one symbol and its extra bits. It returns its entry and value.
func (d *decoder) symbol(table []uint32, tableBits uint) (e uint32, value int) {
	d.refill()
	e = table[d.bits&(1<<tableBits-1)]
	if e&isTable != 0 {
		d.take(tableBits)
		e = table[e>>16+uint32(d.bits)&(1<<(e>>8&15)-1)]
	}
	return e, int(e>>16 + d.take(uint(e&0xff))>>(e>>8&15))
}

// margin is the room that fast needs for one turn: two literals, a match and
// what is copied beyond it.
const margin = 2 + maxMatch + 16

// fast decodes symbols as long as there are 16 bytes of input, more than it
// takes in one turn, and margin bytes of room, so that neither needs a check.
// It reports whether the block ended.
func (d *decoder) fast(t *tables) (done bool, err error) {
	in, pos, bitbuf, n := d.in, d.pos, d.bits, d.n
	out, op := d.out, d.op
	for pos <= len(in)-16 && op <= len(out)-margin {
		bitbuf |= binary.LittleEndian.Uint64(in[pos:]) << (n & 63)
		pos += int(63-n) >> 3
		n |= 56
		// Three literals take at most 33 bits, two and a length 42.
		e := t.lit[bitbuf&(1<<litBits-1)]
		if e&isLiteral != 0 {
			bitbuf >>= e & 63
			n -= uint(e & 63)
			out[op] = byte(e >> 16)
			op++
			e = t.lit[bitbuf&(1<<litBits-1)]
			if e&isLiteral != 0 {
				bitbuf >>= e & 63
				n -= uint(e & 63)
				out[op] = byte(e >> 16)
				op++
				e = t.lit[bitbuf&(1<<litBits-1)]
				if e&isLiteral != 0 {
					bitbuf >>= e & 63
					n -= uint(e & 63)
					out[op] = byte(e >> 16)
					op++
					continue
				}
			}
		}
		if e&isSpecial != 0 {
			if e&isTable != 0 {
				bitbuf >>= litBits
				n -= litBits
				e = t.lit[e>>16+uint32(bitbuf)&(1<<(e>>8&15)-1)]
				if e&isLiteral != 0 {
					bitbuf >>= e & 63
					n -= uint(e & 63)
					out[op] = byte(e >> 16)
					op++
					continue
				}
			}
			if e&isSpecial != 0 {
				d.pos, d.bits, d.n, d.op = pos, bitbuf>>(e&63), n-uint(e&63), op
				if e&isEnd == 0 {
					return true, d.corrupt()
				}
				return true, nil
			}
		}
		length := int(e>>16 + uint32(bitbuf)&(1<<(e&31)-1)>>(e>>8&15))
		bitbuf >>= e & 63
		n -= uint(e & 63)

		// A distance takes at most 28 bits.
		bitbuf |= binary.LittleEndian.Uint64(in[pos:]) << (n & 63)
		pos += int(63-n) >> 3
		n |= 56
		e = t.dist[bitbuf&(1<<distBits-1)]
		if e&isTable != 0 {
			bitbuf >>= distBits
			n -= distBits
			e = t.dist[e>>16+uint32(bitbuf)&(1<<(e>>8&15)-1)]
		}
		dist := int(e>>16 + uint32(bitbuf)&(1<<(e&31)-1)>>(e>>8&15))
		bitbuf >>= e & 63
		n -= uint(e & 63)
		if e&isSpecial != 0 || dist > op-d.base {
			d.pos, d.bits, d.n = pos, bitbuf, n
			return true, d.corrupt()
		}

		copyMatch(out, op, dist, length)
		op += length
	}
	d.pos, d.bits, d.n, d.op = pos, bitbuf, n, op
	return false, nil
}

// copyMatch copies length bytes from dist bytes before op to op. It copies
// whole words, up to 15 bytes too many, which the next symbols overwrite.
func copyMatch(out []byte, op, dist, length int) {
	from, end := op-dist, op+length
	switch {
	case dist >= 16:
		for ; op < end; op, from = op+16, from+16 {
			*(*[16]byte)(out[op:]) = *(*[16]byte)(out[from:])
		}
	case dist >= 8:
		for ; op < end; op, from = op+8, from+8 {
			*(*[8]byte)(out[op:]) = *(*[8]byte)(out[from:])
		}
	default:
		// Repeat the dist bytes to fill a word. It can be written again after
		// a multiple of them.
		word := binary.LittleEndian.Uint64(out[from:]) & (1<<(8*dist) - 1)
		for shift := 8 * dist; shift < 64; shift *= 2 {
			word |= word << shift
		}
		for step := 8 - 8%dist; op < end; op += step {
			binary.LittleEndian.PutUint64(out[op:], word)
		}
	}
}

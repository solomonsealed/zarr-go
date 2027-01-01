package blosc

import (
	"encoding/binary"
	"math/bits"
)

// Byte shuffle and bit shuffle as implemented by c-blosc 1.21
// (shuffle-generic.h, bitshuffle-generic.c and the dispatchers in shuffle.c).
// The SSE2/AVX2 variants produce the same bytes as the generic code.
//
// Both are transpositions, which the common element sizes do on 8-byte words:
// swapLanes exchanges one bit of the index of a lane within its word with one
// bit of the index of the word, for eight or more bytes at once.

// step is how many elements the word-wise kernels take at once. Converting
// the slices of a step to array pointers checks their bounds once for all of
// its words.
const step = 64

// Masks of the lower lane of each pair, for lanes of 1 bit to 4 bytes.
const (
	lane1  = 0x5555555555555555
	lane2  = 0x3333333333333333
	lane4  = 0x0F0F0F0F0F0F0F0F
	lane8  = 0x00FF00FF00FF00FF
	lane16 = 0x0000FFFF0000FFFF
	lane32 = 0x00000000FFFFFFFF
)

// swapLanes exchanges the upper lanes of a with the lower lanes of b, for
// lanes of width bits whose lower ones mask selects.
func swapLanes(a, b uint64, width uint, mask uint64) (uint64, uint64) {
	t := (a>>width ^ b) & mask
	return a ^ t<<width, b ^ t
}

func load(b []byte) uint64     { return binary.LittleEndian.Uint64(b) }
func store(b []byte, x uint64) { binary.LittleEndian.PutUint64(b, x) }

// Shuffle gathers byte j of every element of typesize bytes into row j of dst,
// which has the length of src. Trailing bytes that do not form a whole element
// are copied unchanged. It is also the shuffle filter of HDF5 and numcodecs.
func Shuffle(typesize int, src, dst []byte) { shuffle(typesize, src, dst) }

// Unshuffle is the inverse of Shuffle.
func Unshuffle(typesize int, src, dst []byte) { unshuffle(typesize, src, dst) }

// shuffle is blosc_internal_shuffle: byte j of every element is gathered
// into row j. Trailing bytes that do not form a whole element are copied
// unchanged.
func shuffle(typesize int, src, dst []byte) {
	n := len(src) / typesize
	i := 0
	switch typesize {
	case 1:
		copy(dst, src)
		return
	case 2:
		i = shuffle2(n, src, dst)
	case 4:
		i = shuffle4(n, src, dst)
	case 8:
		i = shuffle8(n, src, dst)
	}
	for j := range typesize {
		row := dst[j*n+i : (j+1)*n]
		p := i*typesize + j
		for k := range row {
			row[k] = src[p]
			p += typesize
		}
	}
	copy(dst[n*typesize:len(src)], src[n*typesize:])
}

// unshuffle is blosc_internal_unshuffle, the inverse of shuffle.
func unshuffle(typesize int, src, dst []byte) {
	n := len(src) / typesize
	i := 0
	switch typesize {
	case 1:
		copy(dst, src)
		return
	case 2:
		i = unshuffle2(n, src, dst)
	case 4:
		i = unshuffle4(n, src, dst)
	case 8:
		i = unshuffle8(n, src, dst)
	}
	for j := range typesize {
		row := src[j*n+i : (j+1)*n]
		p := i*typesize + j
		for _, b := range row {
			dst[p] = b
			p += typesize
		}
	}
	copy(dst[n*typesize:len(src)], src[n*typesize:])
}

// The kernels below shuffle the first elements of n, as many as fill whole
// steps, and return their number.

func shuffle2(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		s := (*[2 * step]byte)(src[2*i:])
		d0 := (*[step]byte)(dst[i:])
		d1 := (*[step]byte)(dst[n+i:])
		for k := 0; k < step; k += 8 {
			a, b := load(s[2*k:]), load(s[2*k+8:])
			w0, w1 := a&lane32|b<<32, a>>32|b&^lane32
			w0, w1 = swapLanes(w0, w1, 16, lane16)
			w0, w1 = swapLanes(w0, w1, 8, lane8)
			store(d0[k:], w0)
			store(d1[k:], w1)
		}
	}
	return i
}

func unshuffle2(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		d := (*[2 * step]byte)(dst[2*i:])
		s0 := (*[step]byte)(src[i:])
		s1 := (*[step]byte)(src[n+i:])
		for k := 0; k < step; k += 8 {
			w0, w1 := swapLanes(load(s0[k:]), load(s1[k:]), 8, lane8)
			w0, w1 = swapLanes(w0, w1, 16, lane16)
			store(d[2*k:], w0&lane32|w1<<32)
			store(d[2*k+8:], w0>>32|w1&^lane32)
		}
	}
	return i
}

func shuffle4(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		s := (*[4 * step]byte)(src[4*i:])
		d0 := (*[step]byte)(dst[i:])
		d1 := (*[step]byte)(dst[n+i:])
		d2 := (*[step]byte)(dst[2*n+i:])
		d3 := (*[step]byte)(dst[3*n+i:])
		for k := 0; k < step; k += 8 {
			a, b, c, d := load(s[4*k:]), load(s[4*k+8:]), load(s[4*k+16:]), load(s[4*k+24:])
			w0, w1 := a&lane32|c<<32, a>>32|c&^lane32
			w2, w3 := b&lane32|d<<32, b>>32|d&^lane32
			w0, w2 = swapLanes(w0, w2, 16, lane16)
			w1, w3 = swapLanes(w1, w3, 16, lane16)
			w0, w1 = swapLanes(w0, w1, 8, lane8)
			w2, w3 = swapLanes(w2, w3, 8, lane8)
			store(d0[k:], w0)
			store(d1[k:], w1)
			store(d2[k:], w2)
			store(d3[k:], w3)
		}
	}
	return i
}

func unshuffle4(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		d := (*[4 * step]byte)(dst[4*i:])
		s0 := (*[step]byte)(src[i:])
		s1 := (*[step]byte)(src[n+i:])
		s2 := (*[step]byte)(src[2*n+i:])
		s3 := (*[step]byte)(src[3*n+i:])
		for k := 0; k < step; k += 8 {
			w0, w1 := swapLanes(load(s0[k:]), load(s1[k:]), 8, lane8)
			w2, w3 := swapLanes(load(s2[k:]), load(s3[k:]), 8, lane8)
			w0, w2 = swapLanes(w0, w2, 16, lane16)
			w1, w3 = swapLanes(w1, w3, 16, lane16)
			// w0 holds elements 0 and 4, w1 1 and 5, w2 2 and 6, w3 3 and 7.
			binary.LittleEndian.PutUint32(d[4*k:], uint32(w0))
			binary.LittleEndian.PutUint32(d[4*k+4:], uint32(w1))
			binary.LittleEndian.PutUint32(d[4*k+8:], uint32(w2))
			binary.LittleEndian.PutUint32(d[4*k+12:], uint32(w3))
			binary.LittleEndian.PutUint32(d[4*k+16:], uint32(w0>>32))
			binary.LittleEndian.PutUint32(d[4*k+20:], uint32(w1>>32))
			binary.LittleEndian.PutUint32(d[4*k+24:], uint32(w2>>32))
			binary.LittleEndian.PutUint32(d[4*k+28:], uint32(w3>>32))
		}
	}
	return i
}

func shuffle8(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		s := (*[8 * step]byte)(src[8*i:])
		d0 := (*[step]byte)(dst[i:])
		d1 := (*[step]byte)(dst[n+i:])
		d2 := (*[step]byte)(dst[2*n+i:])
		d3 := (*[step]byte)(dst[3*n+i:])
		d4 := (*[step]byte)(dst[4*n+i:])
		d5 := (*[step]byte)(dst[5*n+i:])
		d6 := (*[step]byte)(dst[6*n+i:])
		d7 := (*[step]byte)(dst[7*n+i:])
		for k := 0; k < step; k += 8 {
			w0, w1, w2, w3 := load(s[8*k:]), load(s[8*k+8:]), load(s[8*k+16:]), load(s[8*k+24:])
			w4, w5, w6, w7 := load(s[8*k+32:]), load(s[8*k+40:]), load(s[8*k+48:]), load(s[8*k+56:])
			w0, w4 = swapLanes(w0, w4, 32, lane32)
			w1, w5 = swapLanes(w1, w5, 32, lane32)
			w2, w6 = swapLanes(w2, w6, 32, lane32)
			w3, w7 = swapLanes(w3, w7, 32, lane32)
			w0, w2 = swapLanes(w0, w2, 16, lane16)
			w1, w3 = swapLanes(w1, w3, 16, lane16)
			w4, w6 = swapLanes(w4, w6, 16, lane16)
			w5, w7 = swapLanes(w5, w7, 16, lane16)
			w0, w1 = swapLanes(w0, w1, 8, lane8)
			w2, w3 = swapLanes(w2, w3, 8, lane8)
			w4, w5 = swapLanes(w4, w5, 8, lane8)
			w6, w7 = swapLanes(w6, w7, 8, lane8)
			store(d0[k:], w0)
			store(d1[k:], w1)
			store(d2[k:], w2)
			store(d3[k:], w3)
			store(d4[k:], w4)
			store(d5[k:], w5)
			store(d6[k:], w6)
			store(d7[k:], w7)
		}
	}
	return i
}

func unshuffle8(n int, src, dst []byte) int {
	i := 0
	for ; i+step <= n; i += step {
		d := (*[8 * step]byte)(dst[8*i:])
		s0 := (*[step]byte)(src[i:])
		s1 := (*[step]byte)(src[n+i:])
		s2 := (*[step]byte)(src[2*n+i:])
		s3 := (*[step]byte)(src[3*n+i:])
		s4 := (*[step]byte)(src[4*n+i:])
		s5 := (*[step]byte)(src[5*n+i:])
		s6 := (*[step]byte)(src[6*n+i:])
		s7 := (*[step]byte)(src[7*n+i:])
		for k := 0; k < step; k += 8 {
			w0, w1 := swapLanes(load(s0[k:]), load(s1[k:]), 8, lane8)
			w2, w3 := swapLanes(load(s2[k:]), load(s3[k:]), 8, lane8)
			w0, w2 = swapLanes(w0, w2, 16, lane16)
			w1, w3 = swapLanes(w1, w3, 16, lane16)
			w4, w5 := swapLanes(load(s4[k:]), load(s5[k:]), 8, lane8)
			w6, w7 := swapLanes(load(s6[k:]), load(s7[k:]), 8, lane8)
			w4, w6 = swapLanes(w4, w6, 16, lane16)
			w5, w7 = swapLanes(w5, w7, 16, lane16)
			store(d[8*k:], w0&lane32|w4<<32)
			store(d[8*k+8:], w1&lane32|w5<<32)
			store(d[8*k+16:], w2&lane32|w6<<32)
			store(d[8*k+24:], w3&lane32|w7<<32)
			store(d[8*k+32:], w0>>32|w4&^lane32)
			store(d[8*k+40:], w1>>32|w5&^lane32)
			store(d[8*k+48:], w2>>32|w6&^lane32)
			store(d[8*k+56:], w3>>32|w7&^lane32)
		}
	}
	return i
}

// transBit8x8 is TRANS_BIT_8X8: transpose the 8x8 bit matrix held in x
// (byte m of the little-endian word is row m). It is its own inverse.
func transBit8x8(x uint64) uint64 {
	t := (x ^ (x >> 7)) & 0x00AA00AA00AA00AA
	x = x ^ t ^ (t << 7)
	t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCC
	x = x ^ t ^ (t << 14)
	t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0
	x = x ^ t ^ (t << 28)
	return x
}

// swapBytes exchanges the index of each byte in its word with the index of
// the word: byte m of word k becomes byte k of word m. It is its own inverse.
func swapBytes(w0, w1, w2, w3, w4, w5, w6, w7 uint64) (_, _, _, _, _, _, _, _ uint64) {
	w0, w4 = swapLanes(w0, w4, 32, lane32)
	w1, w5 = swapLanes(w1, w5, 32, lane32)
	w2, w6 = swapLanes(w2, w6, 32, lane32)
	w3, w7 = swapLanes(w3, w7, 32, lane32)
	w0, w2 = swapLanes(w0, w2, 16, lane16)
	w1, w3 = swapLanes(w1, w3, 16, lane16)
	w4, w6 = swapLanes(w4, w6, 16, lane16)
	w5, w7 = swapLanes(w5, w7, 16, lane16)
	w0, w1 = swapLanes(w0, w1, 8, lane8)
	w2, w3 = swapLanes(w2, w3, 8, lane8)
	w4, w5 = swapLanes(w4, w5, 8, lane8)
	w6, w7 = swapLanes(w6, w7, 8, lane8)
	return w0, w1, w2, w3, w4, w5, w6, w7
}

// swapBits exchanges the index of each bit in its byte with the index of the
// word: bit m of every byte of word k becomes bit k of that byte of word m.
// It is its own inverse.
func swapBits(w0, w1, w2, w3, w4, w5, w6, w7 uint64) (_, _, _, _, _, _, _, _ uint64) {
	w0, w4 = swapLanes(w0, w4, 4, lane4)
	w1, w5 = swapLanes(w1, w5, 4, lane4)
	w2, w6 = swapLanes(w2, w6, 4, lane4)
	w3, w7 = swapLanes(w3, w7, 4, lane4)
	w0, w2 = swapLanes(w0, w2, 2, lane2)
	w1, w3 = swapLanes(w1, w3, 2, lane2)
	w4, w6 = swapLanes(w4, w6, 2, lane2)
	w5, w7 = swapLanes(w5, w7, 2, lane2)
	w0, w1 = swapLanes(w0, w1, 1, lane1)
	w2, w3 = swapLanes(w2, w3, 1, lane1)
	w4, w5 = swapLanes(w4, w5, 1, lane1)
	w6, w7 = swapLanes(w6, w7, 1, lane1)
	return w0, w1, w2, w3, w4, w5, w6, w7
}

// bitTranspose is bshuf_trans_bit_elem for n elements (n a multiple of 8):
// output row 8*j+k (n/8 bytes) holds bit k of byte j of every element,
// element i at bit i%8 of byte i/8.
//
// Element sizes 1, 2, 4 and 8 take 64 elements at once. swapBytes gathers, for
// each byte j and each e below 8, the word whose byte m is byte j of element
// 8*m+e, and swapBits turns the eight words of a byte into those of its rows.
func bitTranspose(typesize, n int, src, dst []byte) {
	nb := n / 8
	i := 0
	switch typesize {
	case 1, 2, 4, 8:
		log := bits.TrailingZeros8(uint8(typesize)) & 3
		var rows [64]uint64 // 8*j+e
		for ; i+64 <= n; i += 64 {
			for g := range typesize {
				s, t := src[i*typesize+8*g:], 8*typesize
				w0, w1, w2, w3, w4, w5, w6, w7 := swapBytes(load(s), load(s[t:]), load(s[2*t:]), load(s[3*t:]),
					load(s[4*t:]), load(s[5*t:]), load(s[6*t:]), load(s[7*t:]))
				at := func(m int) int { return (8*(m&(typesize-1)) + (8*g+m)>>log) & 63 }
				rows[at(0)], rows[at(1)], rows[at(2)], rows[at(3)] = w0, w1, w2, w3
				rows[at(4)], rows[at(5)], rows[at(6)], rows[at(7)] = w4, w5, w6, w7
			}
			for j := range typesize {
				r := (*[8]uint64)(rows[8*(j&7):])
				w0, w1, w2, w3, w4, w5, w6, w7 := swapBits(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])
				d := dst[8*j*nb+i/8:]
				store(d, w0)
				store(d[nb:], w1)
				store(d[2*nb:], w2)
				store(d[3*nb:], w3)
				store(d[4*nb:], w4)
				store(d[5*nb:], w5)
				store(d[6*nb:], w6)
				store(d[7*nb:], w7)
			}
		}
	default:
		var row [64]byte
		for ; i+64 <= n; i += 64 {
			s := src[i*typesize : (i+64)*typesize]
			for j := range typesize {
				for e, p := 0, j; e < 64; e, p = e+1, p+typesize {
					row[e] = s[p]
				}
				w0, w1, w2, w3, w4, w5, w6, w7 := swapBits(swapBytes(load(row[0:]), load(row[8:]), load(row[16:]), load(row[24:]),
					load(row[32:]), load(row[40:]), load(row[48:]), load(row[56:])))
				d := dst[8*j*nb+i/8:]
				store(d, w0)
				store(d[nb:], w1)
				store(d[2*nb:], w2)
				store(d[3*nb:], w3)
				store(d[4*nb:], w4)
				store(d[5*nb:], w5)
				store(d[6*nb:], w6)
				store(d[7*nb:], w7)
			}
		}
	}
	for ; i < n; i += 8 {
		for j := range typesize {
			var x uint64
			for e := range 8 {
				x |= uint64(src[(i+e)*typesize+j]) << (8 * e)
			}
			x = transBit8x8(x)
			for k := range 8 {
				dst[(8*j+k)*nb+i/8] = byte(x >> (8 * k))
			}
		}
	}
}

// bitUntranspose is bshuf_untrans_bit_elem, the inverse of bitTranspose.
func bitUntranspose(typesize, n int, src, dst []byte) {
	nb := n / 8
	i := 0
	switch typesize {
	case 1, 2, 4, 8:
		log := bits.TrailingZeros8(uint8(typesize)) & 3
		var rows [64]uint64
		for ; i+64 <= n; i += 64 {
			for j := range typesize {
				s := src[8*j*nb+i/8:]
				r := (*[8]uint64)(rows[8*(j&7):])
				r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7] = swapBits(load(s), load(s[nb:]), load(s[2*nb:]), load(s[3*nb:]),
					load(s[4*nb:]), load(s[5*nb:]), load(s[6*nb:]), load(s[7*nb:]))
			}
			for g := range typesize {
				at := func(m int) int { return (8*(m&(typesize-1)) + (8*g+m)>>log) & 63 }
				w0, w1, w2, w3, w4, w5, w6, w7 := swapBytes(rows[at(0)], rows[at(1)], rows[at(2)], rows[at(3)],
					rows[at(4)], rows[at(5)], rows[at(6)], rows[at(7)])
				d, t := dst[i*typesize+8*g:], 8*typesize
				store(d, w0)
				store(d[t:], w1)
				store(d[2*t:], w2)
				store(d[3*t:], w3)
				store(d[4*t:], w4)
				store(d[5*t:], w5)
				store(d[6*t:], w6)
				store(d[7*t:], w7)
			}
		}
	default:
		var row [64]byte
		for ; i+64 <= n; i += 64 {
			d := dst[i*typesize : (i+64)*typesize]
			for j := range typesize {
				s := src[8*j*nb+i/8:]
				w0, w1, w2, w3, w4, w5, w6, w7 := swapBytes(swapBits(load(s), load(s[nb:]), load(s[2*nb:]), load(s[3*nb:]),
					load(s[4*nb:]), load(s[5*nb:]), load(s[6*nb:]), load(s[7*nb:])))
				store(row[0:], w0)
				store(row[8:], w1)
				store(row[16:], w2)
				store(row[24:], w3)
				store(row[32:], w4)
				store(row[40:], w5)
				store(row[48:], w6)
				store(row[56:], w7)
				for e, p := 0, j; e < 64; e, p = e+1, p+typesize {
					d[p] = row[e]
				}
			}
		}
	}
	for ; i < n; i += 8 {
		for j := range typesize {
			var x uint64
			for k := range 8 {
				x |= uint64(src[(8*j+k)*nb+i/8]) << (8 * k)
			}
			x = transBit8x8(x)
			for e := range 8 {
				dst[(i+e)*typesize+j] = byte(x >> (8 * e))
			}
		}
	}
}

// bitshuffle is blosc_internal_bitshuffle (c-blosc 1.x): when the number of
// whole elements is a multiple of 8 they are bit-transposed and the trailing
// bytes copied; otherwise the whole block is copied unchanged.
func bitshuffle(typesize int, src, dst []byte) {
	n := len(src) / typesize
	if n%8 != 0 {
		copy(dst, src)
		return
	}
	bitTranspose(typesize, n, src, dst)
	copy(dst[n*typesize:len(src)], src[n*typesize:])
}

// bitunshuffle reverses bitshuffle. Blosc format version 2 (c-blosc 1.x)
// stores blocks whose element count is not a multiple of 8 unchanged; later
// format versions (c-blosc2) transpose the largest multiple of 8 elements
// and store the remainder verbatim.
func bitunshuffle(typesize int, src, dst []byte, version byte) {
	n := len(src) / typesize
	if n%8 != 0 {
		if version <= 2 {
			copy(dst, src)
			return
		}
		n -= n % 8
	}
	bitUntranspose(typesize, n, src, dst)
	copy(dst[n*typesize:len(src)], src[n*typesize:])
}

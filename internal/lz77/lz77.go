// Package lz77 copies the matches of LZ77 data for decoders.
//
// A match copies bytes one after another. If it is longer than its offset, it
// repeats what it has written. Most matches are a few bytes long, for which a
// call of memmove takes longer than the copy itself. So these functions copy
// fixed numbers of bytes, up to 15 too many. That is right for a decoder that
// writes from the start to the end of dst: what comes next overwrites them.
package lz77

import "encoding/binary"

// CopyShort copies a match of up to 18 bytes from offset bytes before op to
// op, and returns true, if the offset is at least 8 and dst has room for 18
// bytes. Decoders call CopyMatch otherwise. This function is there to be
// inlined.
func CopyShort(dst []byte, op, offset, length int) bool {
	if offset < 8 || length > 18 || op > len(dst)-18 {
		return false
	}
	// The source can end in the bytes just written, so take eight at a time.
	d, s := (*[18]byte)(dst[op:]), (*[18]byte)(dst[op-offset:])
	*(*[8]byte)(d[:8]) = *(*[8]byte)(s[:8])
	*(*[8]byte)(d[8:16]) = *(*[8]byte)(s[8:16])
	*(*[2]byte)(d[16:]) = *(*[2]byte)(s[16:])
	return true
}

// CopyMatch copies length bytes from offset bytes before op to op. offset is
// from 1 to op, and op+length is at most len(dst).
func CopyMatch(dst []byte, op, offset, length int) {
	from, end := op-offset, op+length
	if length > 64 || end > len(dst)-16 {
		// Each copy doubles the number of bytes that the next one can take.
		for op < end {
			op += copy(dst[op:end], dst[from:op])
		}
		return
	}
	switch {
	case offset >= 16:
		for ; op < end; op, from = op+16, from+16 {
			*(*[16]byte)(dst[op:]) = *(*[16]byte)(dst[from:])
		}
	case offset >= 8:
		for ; op < end; op, from = op+8, from+8 {
			*(*[8]byte)(dst[op:]) = *(*[8]byte)(dst[from:])
		}
	default:
		// Repeat the bytes to fill a word. It can be written again after a
		// multiple of the offset.
		word := binary.LittleEndian.Uint64(dst[from:]) & (1<<(8*offset) - 1)
		for shift := 8 * offset; shift < 64; shift *= 2 {
			word |= word << shift
		}
		for step := 8 - 8%offset; op < end; op += step {
			binary.LittleEndian.PutUint64(dst[op:], word)
		}
	}
}

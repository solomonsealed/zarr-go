package zarr

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
)

// utf32Slow is utf32String as it was: at every NUL it looked at the rest
// of the element, which took time in the square of the element's length.
func utf32Slow(b []byte) string {
	var sb strings.Builder
	for j := 0; j+4 <= len(b); j += 4 {
		r := binary.LittleEndian.Uint32(b[j:])
		if r == 0 {
			rest := b[j:]
			if bytes.Count(rest, []byte{0}) == len(rest) {
				break
			}
		}
		sb.WriteRune(rune(r))
	}
	return sb.String()
}

func utf32Element(points ...uint32) []byte {
	b := make([]byte, 4*len(points))
	for i, p := range points {
		binary.LittleEndian.PutUint32(b[4*i:], p)
	}
	return b
}

// TestUTF32String checks the text of a fixed-length UTF-32 element: the
// NULs after the last character are padding, those before it are text.
func TestUTF32String(t *testing.T) {
	for _, tc := range []struct {
		in   []byte
		want string
	}{
		{nil, ""},
		{utf32Element(0, 0, 0), ""},
		{utf32Element('a', 'b', 0, 0), "ab"},
		{utf32Element('a', 0, 'b', 0), "a\x00b"},
		{utf32Element(0, 0, 'x'), "\x00\x00x"},
		{utf32Element('h', 0xe9, 0x1f600), "hé😀"},
		{utf32Element(0x110000, 0xd800, 'a'), "\ufffd\ufffda"},
		// Bytes after the last whole code point are not text, but a NUL
		// before them is.
		{append(utf32Element('a'), 0, 1), "a"},
		{append(utf32Element(0), 0, 1), "\x00"},
		{append(utf32Element('a'), 0, 0), "a"},
	} {
		if got := utf32String(tc.in); got != tc.want {
			t.Errorf("% x reads as %q, want %q", tc.in, got, tc.want)
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 20000 {
		b := make([]byte, rng.IntN(41))
		for i := range b {
			if rng.IntN(3) == 0 {
				b[i] = byte(rng.IntN(4))
			}
		}
		if got, want := utf32String(b), utf32Slow(b); got != want {
			t.Fatalf("% x reads as %q, want %q", b, got, want)
		}
	}
}

// BenchmarkUTF32StringOfNULs reads an element of NULs that ends with one
// character, so that every NUL is text. The time is in proportion to the
// element's length: each size reads as many bytes a second.
func BenchmarkUTF32StringOfNULs(b *testing.B) {
	for _, n := range []int{25_000, 100_000, 400_000} {
		el := make([]byte, 4*n)
		binary.LittleEndian.PutUint32(el[4*(n-1):], 'x')
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			b.SetBytes(int64(len(el)))
			for b.Loop() {
				utf32String(el)
			}
		})
	}
}

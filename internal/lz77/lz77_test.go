package lz77

import (
	"bytes"
	"testing"
)

// Both functions must give what copying byte by byte gives, for matches that
// overlap and for those that do not, with any room behind them. They may
// write up to 15 bytes more, or 18 in all, but not beyond dst.
func TestCopy(t *testing.T) {
	const before = 300
	start := make([]byte, before+400)
	for i := range start {
		start[i] = byte(i*i>>3 + i)
	}
	want, got := make([]byte, len(start)), make([]byte, len(start))
	for _, copyMatch := range []func(dst []byte, op, offset, length int){
		CopyMatch,
		func(dst []byte, op, offset, length int) {
			fits := offset >= 8 && length <= 18 && len(dst)-op >= 18
			if did := CopyShort(dst, op, offset, length); did != fits {
				t.Fatalf("CopyShort of %d bytes from %d back, %d bytes of room: %v, want %v", length, offset, len(dst)-op, did, fits)
			} else if !did {
				CopyMatch(dst, op, offset, length)
			}
		},
	} {
		for offset := 1; offset <= before; offset++ {
			if offset > 40 && offset%37 != 0 && offset != before {
				continue
			}
			for length := range 300 {
				if length > 80 && length%29 != 0 {
					continue
				}
				for _, room := range []int{0, 1, 7, 14, 15, 16, 17, 40} {
					end := before + length
					copy(want, start)
					for i := before; i < end; i++ {
						want[i] = want[i-offset]
					}
					copy(got, start)
					copyMatch(got[:end+room], before, offset, length)
					if !bytes.Equal(got[:end], want[:end]) {
						t.Fatalf("%d bytes from %d back, %d bytes of room: other bytes than one by one", length, offset, room)
					}
					if last := max(end+15, before+18); !bytes.Equal(got[min(end+room, last):], want[min(end+room, last):]) {
						t.Fatalf("%d bytes from %d back, %d bytes of room: written too far", length, offset, room)
					}
				}
			}
		}
	}
}

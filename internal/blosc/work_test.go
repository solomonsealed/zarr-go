package blosc

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// fillWork leaves buffers of n bytes, full of b, for the next calls to work in.
func fillWork(n int, b byte) {
	var bufs []*[]byte
	for range 4 {
		w := getWork(n)
		for i := range *w {
			(*w)[i] = b
		}
		bufs = append(bufs, w)
	}
	for _, w := range bufs {
		putWork(w)
	}
}

// Work buffers hold what earlier calls left there. Nothing of it may get into a
// frame or into decoded data, also if a frame is damaged.
func TestOldWorkIsNotSeen(t *testing.T) {
	rng := rand.New(rand.NewPCG(153, 0))
	decode := func(frame []byte) string {
		out, err := Decompress(frame)
		return fmt.Sprintf("%x %v", out, err)
	}
	good, all := 0, 0
	for _, seed := range corruptionSeeds() {
		for range 400 {
			frame := bytes.Clone(seed)
			for range rng.IntN(4) {
				at := rng.IntN(len(frame))
				if rng.IntN(2) == 0 {
					at = rng.IntN(min(len(frame), headerLen+8)) // the header, or where the blocks are
				}
				frame[at] ^= byte(1 << rng.IntN(8))
			}
			fillWork(8<<10, 0) // the chunks have 3,000 bytes
			zeros := decode(frame)
			fillWork(8<<10, 0xff)
			if ones := decode(frame); ones != zeros {
				t.Fatalf("frame %x decodes to\n%.200s\nand\n%.200s", frame[:min(len(frame), 60)], zeros, ones)
			}
			all++
			if len(zeros) > 0 && zeros[0] != ' ' {
				good++
			}
		}
	}
	if good < all/10 || good > all*9/10 {
		t.Errorf("%d of %d frames decode", good, all)
	}
	for _, c := range []string{"blosclz", "lz4", "lz4hc", "zlib", "zstd", "snappy"} {
		for shuffle := range 3 {
			for _, typesize := range []int{1, 2, 4, 7, 8} {
				n := rng.IntN(100_000)
				src := make([]byte, n)
				for i := range src {
					src[i] = byte(i/typesize) & byte(rng.IntN(8))
				}
				o := Options{Compressor: c, Level: 1 + rng.IntN(9), Shuffle: shuffle, TypeSize: typesize}
				fillWork(n+headerLen, 0)
				zeros, err := Compress(src, o)
				if err != nil {
					t.Fatal(err)
				}
				fillWork(n+headerLen, 0xff)
				if ones, err := Compress(src, o); err != nil || !bytes.Equal(ones, zeros) {
					t.Fatalf("%+v, %d bytes: another frame, %v", o, n, err)
				}
			}
		}
	}
}

// Once the work buffers are there, decoding allocates the chunk, and encoding the
// frame. Both took two to four times the chunk.
func TestWorkIsReused(t *testing.T) {
	src, err := genSpec("walk32:1048576:153")
	if err != nil {
		t.Fatal(err)
	}
	// The least of several calls: the race detector makes sync.Pool drop some.
	least := func(f func()) uint64 {
		n := uint64(math.MaxUint64)
		for range 12 {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			f()
			runtime.ReadMemStats(&after)
			n = min(n, after.TotalAlloc-before.TotalAlloc)
		}
		return n
	}
	for _, c := range []string{"blosclz", "lz4", "zstd"} {
		for _, shuffle := range []int{NoShuffle, ByteShuffle, BitShuffle} {
			o := Options{Compressor: c, Level: 5, Shuffle: shuffle, TypeSize: 4}
			frame, err := Compress(src, o)
			if err != nil {
				t.Fatal(err)
			}
			const more = 128 << 10 // tables of the encoders, and size classes
			if n := least(func() { Compress(src, o) }); n > uint64(len(frame)+more) {
				t.Errorf("%+v: encoding allocates %d bytes for a frame of %d", o, n, len(frame))
			}
			if n := least(func() { Decompress(frame) }); n > uint64(len(src)+more) {
				t.Errorf("%+v: decoding allocates %d bytes for a chunk of %d", o, n, len(src))
			}
		}
	}
}

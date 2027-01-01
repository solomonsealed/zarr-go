package zstdenc

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
	"weak"

	"github.com/klauspost/compress/zstd"
)

// repeated returns n bytes whose second half repeats the first, so that an
// encoder finds matches almost n/2 bytes back, if its window reaches so far.
func repeated(n int) []byte {
	rng := rand.New(rand.NewPCG(1, 2))
	out := make([]byte, 0, n+8)
	for len(out) < (n+1)/2 {
		x := rng.Uint64()
		out = append(out, byte(x), byte(x>>8), byte(x>>16), 0, 0, byte(x>>24&3), 7, byte(x>>32&15))
	}
	out = append(out[:(n+1)/2], out[:n/2]...)
	for i := 1000; i < n; i += 5000 {
		out[i]++
	}
	return out
}

// The smaller window and buffers of an encoder, and those of one that was made
// for longer inputs, must not change the output: it is that of the library's
// own encoder with the same options.
func TestSameBytes(t *testing.T) {
	for level := zstd.SpeedFastest; level <= zstd.SpeedBestCompression; level++ {
		for _, o := range []Options{{level, false, false}, {level, true, true}} {
			sizes := []int{0, 1, 1000, 1024, 1025, 64 << 10, 64<<10 + 1, 128 << 10, 128<<10 + 1, 300000, 1<<20 + 1}
			if level <= zstd.SpeedDefault && !o.Checksum && !testing.Short() {
				sizes = append(sizes, 4<<20+1, 8<<20, 8<<20+1)
			}
			opts := []zstd.EOption{zstd.WithEncoderLevel(level), zstd.WithEncoderCRC(o.Checksum), zstd.WithEncoderConcurrency(1), zstd.WithZeroFrames(true)}
			if o.AllLiterals {
				opts = append(opts, zstd.WithAllLitEntropyCompression(true))
			}
			plain, err := zstd.NewWriter(nil, opts...)
			if err != nil {
				t.Fatal(err)
			}
			check := func(n int, in, want []byte) {
				got, err := Compress(in, o)
				if err != nil || !bytes.Equal(got, want) {
					t.Errorf("%+v, %d bytes: %d bytes that differ from the %d of a new encoder (%v)", o, n, len(got), len(want), err)
				}
				if n > 300000 {
					return
				}
				e, err := Get(o, n)
				if err != nil {
					t.Fatal(err)
				}
				defer e.Release()
				for range 2 {
					if got := e.Append([]byte("before"), in); string(got[:6]) != "before" || !bytes.Equal(got[6:], want) {
						t.Errorf("%+v, %d bytes: Append gives %d bytes that differ from the %d of a new encoder", o, n, len(got), len(want))
					}
				}
			}
			var in, want [][]byte
			for i, n := range sizes {
				in = append(in, repeated(n))
				want = append(want, plain.EncodeAll(in[i], nil))
				check(n, in[i], want[i])
			}
			// Again with the encoder for the longest one.
			for i, n := range sizes[:len(sizes)-1] {
				check(n, in[i], want[i])
			}
		}
	}
}

// Encoders are shared by goroutines, but not at the same time, and what
// Compress returns is not written to again.
func TestConcurrent(t *testing.T) {
	var wg sync.WaitGroup
	for g := range 4 * runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			rng := rand.New(rand.NewPCG(uint64(g), 3))
			var in, out [][]byte
			for range 6 {
				b := repeated(1 + rng.IntN(1<<(8+rng.IntN(12))))
				z, err := Compress(b, Options{Level: zstd.SpeedFastest + zstd.EncoderLevel(rng.IntN(3)), Checksum: rng.IntN(2) == 0})
				if err != nil {
					t.Error(err)
				}
				in, out = append(in, b), append(out, z)
			}
			dec, err := zstd.NewReader(nil, zstd.WithDecoderConcurrency(1))
			if err != nil {
				t.Error(err)
				return
			}
			defer dec.Close()
			for i, z := range out {
				if b, err := dec.DecodeAll(z, nil); err != nil || !bytes.Equal(b, in[i]) {
					t.Errorf("%d bytes do not come back: %v", len(in[i]), err)
				}
			}
		})
	}
	wg.Wait()
}

// As many encoders as can run at once are in use, and no more.
func TestInUse(t *testing.T) {
	o := Options{Level: zstd.SpeedDefault}
	var held []*Encoder
	for range runtime.GOMAXPROCS(0) {
		e, err := Get(o, 1)
		if err != nil {
			t.Fatal(err)
		}
		if slices.Contains(held, e) {
			t.Fatal("an encoder is in use twice")
		}
		held = append(held, e)
	}
	next := make(chan *Encoder)
	go func() {
		e, err := Get(o, 1)
		if err != nil {
			t.Error(err)
		}
		next <- e
	}()
	select {
	case <-next:
		t.Fatalf("more than %d encoders in use", len(held))
	case <-time.After(20 * time.Millisecond):
	}
	held[0].Release()
	held[0] = <-next
	for _, e := range held {
		e.Release()
	}
}

// One encoder serves inputs of all lengths once it has seen the longest, and
// the garbage collector takes it when it is not used any more.
func TestIdleEncoders(t *testing.T) {
	for level := zstd.SpeedFastest; level <= zstd.SpeedBestCompression; level++ {
		o := Options{Level: level}
		e, err := Get(o, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		e.Append(nil, repeated(1<<20))
		for n, fits := range map[int]bool{1: true, 1000: true, 1 << 20: true, 1<<20 + 1: false, 100 << 20: false} {
			if (n <= e.fits) != fits {
				t.Errorf("%v: an encoder for 1 MiB: fits %d bytes, want %v for %d", level, e.fits, fits, n)
			}
		}
		idle := weak.Make(e)
		e.Release()
		e = nil
		for range 3 { // sync.Pool keeps its content for one collection more
			runtime.GC()
		}
		if idle.Value() != nil {
			t.Errorf("%v: an idle encoder stays in memory", level)
		}
	}
}

func BenchmarkCompress(b *testing.B) {
	for level := zstd.SpeedFastest; level <= zstd.SpeedBestCompression; level++ {
		for _, n := range []int{64 << 10, 1 << 20} {
			in := repeated(n)
			b.Run(fmt.Sprintf("level=%v/%dKiB", level, n>>10), func(b *testing.B) {
				b.SetBytes(int64(n))
				b.ReportAllocs()
				b.RunParallel(func(pb *testing.PB) {
					for pb.Next() {
						if _, err := Compress(in, Options{Level: level}); err != nil {
							b.Error(err)
						}
					}
				})
			})
		}
	}
}

// A frame made of parts holds the same data, whatever the encoder did before, and
// each part starts a block.
func TestAppendParts(t *testing.T) {
	dec, err := zstd.NewReader(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	rng := rand.New(rand.NewPCG(147, 0))
	for _, level := range []zstd.EncoderLevel{zstd.SpeedFastest, zstd.SpeedDefault, zstd.SpeedBetterCompression, zstd.SpeedBestCompression} {
		o := Options{Level: level, AllLiterals: true}
		fresh := map[int][]byte{}
		for round := range 2 {
			for _, n := range []int{1, 2999, 3000, 3001, 5999, 6000, 50_000, 400_000} {
				src := make([]byte, n)
				for i := range src {
					src[i] = byte(i/3000*50 + i%(7+i/3000))
				}
				e, err := Get(o, n)
				if err != nil {
					t.Fatal(err)
				}
				if round == 1 { // leave something in the encoder
					junk := make([]byte, 1+rng.IntN(n))
					e.Append(nil, junk)
					if _, err := e.AppendParts(nil, junk, 100); err != nil {
						t.Fatal(err)
					}
				}
				frame, err := e.AppendParts([]byte("before"), src, 3000)
				e.Release()
				if err != nil || string(frame[:6]) != "before" {
					t.Fatalf("%v, %d bytes: %.10q, %v", level, n, frame, err)
				}
				if round == 0 {
					fresh[n] = frame
				} else if !bytes.Equal(frame, fresh[n]) {
					t.Errorf("%v, %d bytes: another frame from a used encoder", level, n)
				}
				if got, err := dec.DecodeAll(frame[6:], nil); err != nil || !bytes.Equal(got, src) {
					t.Errorf("%v, %d bytes: no round trip, %v", level, n, err)
				}
				var h zstd.Header
				if err := h.Decode(frame[6:]); err != nil || n > 255 && (!h.HasFCS || h.FrameContentSize != uint64(n)) {
					t.Errorf("%v, %d bytes: header %+v, %v", level, n, h, err)
				}
			}
		}
	}
}

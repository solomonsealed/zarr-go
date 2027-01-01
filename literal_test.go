package zarr

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"testing"
)

// noisyHeights returns n x n heights in metres with 3 cm of noise, as a survey
// has them: hardly four bytes of them occur twice.
func noisyHeights(n int) []byte {
	rng := rand.New(rand.NewPCG(1, 2))
	var out []byte
	for i := range n * n {
		y, x := float64(i/n)/float64(n), float64(i%n)/float64(n)
		h := 850 + 120*math.Sin(3*x+1)*math.Cos(2*y) + 25*math.Sin(17*x)*math.Sin(13*y) + 0.03*rng.NormFloat64()
		out = binary.LittleEndian.AppendUint32(out, math.Float32bits(float32(h)))
	}
	return out
}

// Chunks of measured floats get smaller, although nothing in them repeats.
func TestFloatChunksAreCompressed(t *testing.T) {
	ctx := context.Background()
	const n = 512
	heights := noisyHeights(n)
	data := &NDArray{Shape: []uint64{n, n}, DataType: MustDataType("float32"), Data: heights}
	for _, codecs := range [][]CodecSpec{
		nil, // the default, zstd at level 0
		{Zstd(1)},
		{CodecJSON("gzip", `{"level": 1}`)},
		{CodecJSON("gzip", `{"level": 5}`)},
		{CodecJSON("numcodecs.zlib", `{"level": 1}`)},
	} {
		store := NewMemoryStore()
		a, err := CreateArray(ctx, store, "a", ArraySpec{Shape: []uint64{n, n}, ChunkShape: []uint64{n, n}, DataType: "float32", Compressors: codecs}, nil)
		must(t, err)
		must(t, a.Write(ctx, []uint64{0, 0}, data))
		chunk, _, err := store.Get(ctx, "a/c/0/0", ByteRange{})
		must(t, err)
		if len(chunk) > len(heights)*85/100 { // numcodecs: 80 to 81 %
			t.Errorf("%v: %d bytes stored for %d", codecs, len(chunk), len(heights))
		}
		got, err := a.ReadAll(ctx)
		must(t, err)
		if !bytes.Equal(got.Data, heights) {
			t.Errorf("%v: other values", codecs)
		}
	}
}

// Streams of blocks that are stored, coded and matched in any order decode to
// the data, also if later blocks repeat what an earlier one holds. Random bytes
// take hardly more than they have.
func TestDeflateBlocks(t *testing.T) {
	rng := rand.New(rand.NewPCG(148, 0))
	heights := noisyHeights(256)
	piece := []func(n int) []byte{
		func(n int) []byte { // random
			b := make([]byte, n)
			for i := range b {
				b[i] = byte(rng.Uint32())
			}
			return b
		},
		func(n int) []byte { at := rng.IntN(len(heights) - n); return heights[at : at+n] },
		func(n int) []byte { return bytes.Repeat([]byte("abcdefg"), n/7+1)[:n] },
	}
	check := func(what string, in []byte, limit int) {
		t.Helper()
		for _, level := range []int{0, 1} {
			z, err := zstdBytes(in, level, false)
			must(t, err)
			if got, err := unzstd(z); err != nil || !bytes.Equal(got, in) || len(z) > limit {
				t.Errorf("zstd level %d, %s: %d bytes for %d, %v", level, what, len(z), len(in), err)
			}
		}
		for level := -1; level <= 9; level++ {
			z, err := zlibBytes(in, level)
			must(t, err)
			r, err := zlib.NewReader(bytes.NewReader(z))
			must(t, err)
			if got, err := io.ReadAll(r); err != nil || !bytes.Equal(got, in) {
				t.Fatalf("zlib level %d, %s: %d bytes, %v", level, what, len(got), err)
			}
			if got, err := unzlib(z, -1); err != nil || !bytes.Equal(got, in) {
				t.Fatalf("zlib level %d, %s: %d bytes, %v", level, what, len(got), err)
			}
			if len(z) > limit {
				t.Errorf("zlib level %d, %s: %d bytes for %d", level, what, len(z), len(in))
			}
			if level < 0 {
				continue
			}
			g, err := gzipBytes(in, level)
			must(t, err)
			gr, err := gzip.NewReader(bytes.NewReader(g))
			must(t, err)
			if got, err := io.ReadAll(gr); err != nil || !bytes.Equal(got, in) {
				t.Fatalf("gzip level %d, %s: %d bytes, %v", level, what, len(got), err)
			}
		}
	}
	for _, n := range []int{0, 1, smallestCoded - 1, smallestCoded, deflateBlock - 1, deflateBlock, deflateBlock + 1, 2*deflateBlock + 500, 400_000} {
		in := piece[0](n)
		check(fmt.Sprint("random ", n), in, n+n/1000+40)
	}
	for range 12 {
		var in []byte
		for range 1 + rng.IntN(8) {
			in = append(in, piece[rng.IntN(3)](1+rng.IntN(90_000))...)
			if rng.IntN(2) == 0 { // the end again, up to the window of 32 KiB
				in = append(in, in[max(0, len(in)-rng.IntN(32<<10)):]...)
			}
		}
		check("mixed", in, len(in)+len(in)/1000+40)
	}
}

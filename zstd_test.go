package zarr

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// newTestZstdEncoder makes an encoder with zstdBytes' options, with or
// without WithLowerEncoderMem.
func newTestZstdEncoder(t testing.TB, level int, checksum, lowMem bool) *zstd.Encoder {
	enc, err := zstd.NewWriter(nil,
		zstd.WithEncoderLevel(zstd.EncoderLevelFromZstd(level)),
		zstd.WithEncoderCRC(checksum),
		zstd.WithEncoderConcurrency(1),
		zstd.WithLowerEncoderMem(lowMem),
		zstd.WithZeroFrames(true))
	if err != nil {
		t.Fatal(err)
	}
	return enc
}

// elevationChunk is an n × n chunk of a smooth field with fine noise, as
// int32 decimeters or float32.
func elevationChunk(n int, dtype string) []byte {
	out := make([]byte, 0, 4*n*n)
	for i := range n * n {
		y, x := float64(i/n), float64(i%n)
		v := 500 + 120*math.Sin(x/90)*math.Cos(y/130) + 30*math.Sin(x/7+y/11) + float64(i*7919%13)/16
		if dtype == "int32" {
			out = binary.LittleEndian.AppendUint32(out, uint32(int32(v*10)))
		} else {
			out = binary.LittleEndian.AppendUint32(out, math.Float32bits(float32(v)))
		}
	}
	return out
}

// WebAssembly builds encode zstd with WithLowerEncoderMem. The option must
// not change the output, so that chunks are the same bytes on every
// platform: the consistency tests run natively only.
func TestZstdLowEncoderMem(t *testing.T) {
	inputs := [][]byte{{}, []byte("abc"), elevationChunk(64, "int32"), elevationChunk(300, "float32")}
	if !testing.Short() {
		// Larger than zstd's 8 MiB window: the history is moved.
		inputs = append(inputs, elevationChunk(1500, "int32"))
	}
	for _, level := range []int{1, 3, 6, 19} {
		for _, checksum := range []bool{false, true} {
			def := newTestZstdEncoder(t, level, checksum, false)
			low := newTestZstdEncoder(t, level, checksum, true)
			for _, in := range inputs {
				if level == 19 && len(in) > 1<<20 {
					continue // slow
				}
				want := def.EncodeAll(in, nil)
				if got := low.EncodeAll(in, nil); !bytes.Equal(got, want) {
					t.Errorf("level %d, checksum %v, %d bytes: WithLowerEncoderMem changed the output", level, checksum, len(in))
				}
				if got, err := zstdBytes(in, level, checksum); err != nil || !bytes.Equal(got, want) {
					t.Errorf("level %d, checksum %v, %d bytes: zstdBytes gave other bytes (%v)", level, checksum, len(in), err)
				}
			}
		}
	}
}

// BenchmarkZstdEncoderMemory encodes a 1000 × 1000 chunk with a new
// encoder each time, as a short-lived process (a Worker) does once: the
// bytes per op are mostly the encoder's. Level 3 is zstd's default, and
// 9 what blosc uses for clevel 5. Compare mem=default with mem=low, under
// GOOS=js GOARCH=wasm too:
//
//	GOOS=js GOARCH=wasm go test -exec="$(go env GOROOT)/lib/wasm/go_js_wasm_exec" -run '^$' -bench ZstdEncoderMemory
func BenchmarkZstdEncoderMemory(b *testing.B) {
	for _, dtype := range []string{"int32", "float32"} {
		chunk := elevationChunk(1000, dtype)
		for _, level := range []int{3, 9} {
			for _, lowMem := range []bool{false, true} {
				mem := "default"
				if lowMem {
					mem = "low"
				}
				b.Run(fmt.Sprintf("dtype=%s/level=%d/mem=%s", dtype, level, mem), func(b *testing.B) {
					b.SetBytes(int64(len(chunk)))
					b.ReportAllocs()
					for b.Loop() {
						newTestZstdEncoder(b, level, false, lowMem).EncodeAll(chunk, nil)
					}
				})
			}
		}
	}
}

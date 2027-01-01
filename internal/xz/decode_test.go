package xz

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math/rand/v2"
	"testing"

	"github.com/ulikunitz/xz/lzma"
)

// mixedData returns n bytes of text, noise, runs and numbers, which repeat what
// came before at all distances.
func mixedData(rng *rand.Rand, n int) []byte {
	out := make([]byte, 0, n+400)
	for len(out) < n {
		switch k := 1 + rng.IntN(300); rng.IntN(5) {
		case 0:
			for range k {
				out = append(out, byte(rng.Uint32()))
			}
		case 1:
			out = append(out, bytes.Repeat([]byte{byte(rng.IntN(4))}, k)...)
		case 2:
			for i := range k / 4 {
				out = binary.LittleEndian.AppendUint32(out, 0x42000000+uint32(i*rng.IntN(70_000)))
			}
		case 3:
			out = append(out, fmt.Sprintf("chunk %d of %d, ", k, len(out))...)
		default:
			if len(out) > 0 {
				from := rng.IntN(len(out))
				out = append(out, out[from:min(from+k, len(out))]...)
			}
		}
	}
	return out[:n]
}

// The decoders give what was encoded, with all settings, and what another
// decoder gives for streams that are cut or damaged.
func TestDecodersAgree(t *testing.T) {
	rng := rand.New(rand.NewPCG(152, 0))
	whole, both, accepted := 0, 0, 0
	for i := range 120 {
		in := mixedData(rng, []int{1, 40, 3000, 70_000}[rng.IntN(4)])
		lc := rng.IntN(5)
		props := lzma.Properties{LC: lc, LP: rng.IntN(5 - lc), PB: rng.IntN(5)}
		dict := 4096 << rng.IntN(6)
		var buf bytes.Buffer
		var decode func(b []byte) ([]byte, int, error)
		var reference func(b []byte) ([]byte, error)
		var w io.WriteCloser
		var err error
		if i%2 == 0 {
			w, err = lzma.Writer2Config{Properties: &props, DictCap: dict, BufSize: lzma2BufSize}.NewWriter2(&buf)
			decode = func(b []byte) ([]byte, int, error) { return decodeLZMA2(nil, b, uint32(dict), unknownSizes, -1) }
			reference = func(b []byte) ([]byte, error) {
				r, err := lzma.Reader2Config{DictCap: dict}.NewReader2(bytes.NewReader(b))
				if err != nil {
					return nil, err
				}
				out, err := io.ReadAll(r)
				if err == nil && !r.EOS() {
					err = io.ErrUnexpectedEOF
				}
				return out, err
			}
		} else {
			w, err = lzma.WriterConfig{Properties: &props, DictCap: dict, EOSMarker: true}.NewWriter(&buf)
			o := lzmaOptions{lc: uint32(props.LC), lp: uint32(props.LP), pb: uint32(props.PB), dictSize: uint32(dict)}
			decode = func(b []byte) ([]byte, int, error) {
				if len(b) < lzma.HeaderLen {
					return nil, 0, ErrTruncated
				}
				return decodeLZMA1(nil, b[lzma.HeaderLen:], o, -1, -1)
			}
			reference = func(b []byte) ([]byte, error) {
				r, err := lzma.ReaderConfig{DictCap: dict}.NewReader(bytes.NewReader(b))
				if err != nil {
					return nil, err
				}
				return io.ReadAll(r)
			}
		}
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(in); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		enc := buf.Bytes()
		got, n, err := decode(append(bytes.Clone(enc), 0xA5)) // the byte behind is not its own
		if want := len(enc) - i%2*lzma.HeaderLen; err != nil || n != want || !bytes.Equal(got, in) {
			t.Fatalf("stream %d, %+v, dictionary %d: %d bytes from %d of %d, %v", i, props, dict, len(got), n, want, err)
		}
		whole++
		for range 12 {
			bad := bytes.Clone(enc)
			if rng.IntN(4) == 0 {
				bad = bad[:rng.IntN(len(bad))]
			} else {
				from := i % 2 * lzma.HeaderLen // the settings in the header are not decoded here
				bad[from+rng.IntN(len(bad)-from)] ^= byte(1 << rng.IntN(8))
			}
			got, _, err := decode(bad)
			want, refErr := reference(bad)
			if err == nil {
				accepted++
				if refErr != nil || !bytes.Equal(got, want) {
					t.Fatalf("stream %d: %d bytes from a damaged stream, the other decoder gives %d, %v", i, len(got), len(want), refErr)
				}
			} else if refErr != nil {
				both++
			}
		}
	}
	t.Logf("%d whole streams; of the damaged ones, %d fail in both decoders and %d decode", whole, both, accepted)
}

// Decoding allocates the output and a few small objects, however many symbols
// there are.
func TestDecodeAllocations(t *testing.T) {
	in := mixedData(rand.New(rand.NewPCG(152, 1)), 400_000)
	comp, err := Compress(in, FormatXZ, -1, -1, nil)
	if err != nil {
		t.Fatal(err)
	}
	allocs := testing.AllocsPerRun(5, func() {
		if _, err := Decompress(comp, FormatXZ, nil); err != nil {
			t.Fatal(err)
		}
	})
	if allocs > 40 {
		t.Errorf("%v allocations", allocs)
	}
}

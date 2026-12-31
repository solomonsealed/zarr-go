package inflate

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math/rand/v2"
	"slices"
	"testing"
)

// samples returns data of several kinds, each in many lengths.
func samples() map[string][]byte {
	rng := rand.New(rand.NewPCG(1, 2))
	out := map[string][]byte{}
	for _, n := range []int{0, 1, 2, 3, 10, 100, 257, 258, 259, 1000, 32769, 70000} {
		random, few, skewed, repeats := make([]byte, n), make([]byte, n), make([]byte, n), make([]byte, 0, n+1200)
		for i := range random {
			random[i] = byte(rng.Uint32())
			few[i] = byte(rng.IntN(4))
			skewed[i] = byte(rng.ExpFloat64() * 12)
		}
		for len(repeats) < n {
			repeats = append(repeats, bytes.Repeat(random[:min(n, 1+rng.IntN(20))], 1+rng.IntN(60))...)
			random = append(random[1:], random[0])
		}
		text := bytes.Repeat([]byte("the quick brown fox jumps over the lazy dog. "), n/45+1)
		for name, data := range map[string][]byte{"random": random, "zeros": make([]byte, n), "few": few, "skewed": skewed, "repeats": repeats[:n], "text": text[:n]} {
			out[fmt.Sprintf("%s %d", name, n)] = data
		}
	}
	return out
}

// The formats, with their decoders here and in the standard library.
var formats = []struct {
	name   string
	encode func(w io.Writer, level int) (io.WriteCloser, error)
	decode func(out, in []byte, limit int) ([]byte, error)
	std    func(r io.Reader) (io.Reader, error)
}{
	{"deflate",
		func(w io.Writer, level int) (io.WriteCloser, error) { return flate.NewWriter(w, level) },
		func(out, in []byte, limit int) ([]byte, error) {
			out, _, err := Inflate(out, in, limit)
			return out, err
		},
		func(r io.Reader) (io.Reader, error) { return flate.NewReader(r), nil }},
	{"gzip",
		func(w io.Writer, level int) (io.WriteCloser, error) { return gzip.NewWriterLevel(w, level) },
		Gzip,
		func(r io.Reader) (io.Reader, error) { return gzip.NewReader(r) }},
	{"zlib",
		func(w io.Writer, level int) (io.WriteCloser, error) { return zlib.NewWriterLevel(w, level) },
		Zlib,
		func(r io.Reader) (io.Reader, error) { return zlib.NewReader(r) }},
}

// same decodes in with format f here and with the standard library. They must
// agree on the data, on whether in is corrupt and on whether it exceeds limit.
func same(t *testing.T, f int, in []byte, limit int) {
	t.Helper()
	r := bytes.NewReader(in)
	var want []byte
	std, wantErr := formats[f].std(r)
	if wantErr == nil {
		if limit >= 0 {
			std = io.LimitReader(std, int64(limit)+1)
		}
		want, wantErr = io.ReadAll(std)
	}
	// A buffer that is too small has to grow.
	got, err := formats[f].decode(make([]byte, 0, len(in)%50), in, limit)
	if limit >= 0 && len(want) > limit {
		if err != ErrTooLong {
			t.Fatalf("%s, limit %d: %d bytes, %v, want ErrTooLong\n%x", formats[f].name, limit, len(got), err, in)
		}
		return
	}
	// At the end of cut data, compress/flate can ask for more bits than the
	// next symbol has. Here it is decoded and may exceed the limit.
	if err == ErrTooLong && wantErr == io.ErrUnexpectedEOF {
		return
	}
	if (err == nil) != (wantErr == nil) || err == ErrTooLong {
		t.Fatalf("%s, limit %d: %d bytes, %v; the standard library has %d bytes, %v\n%x", formats[f].name, limit, len(got), err, len(want), wantErr, in)
	}
	if err == nil && !bytes.Equal(got, want) {
		t.Fatalf("%s, limit %d: %d bytes that differ from the %d of the standard library\n%x", formats[f].name, limit, len(got), len(want), in)
	}
}

func TestDecode(t *testing.T) {
	for name, data := range samples() {
		for level := flate.HuffmanOnly; level <= flate.BestCompression; level++ {
			if len(data) > 1000 && level > 1 && level < 9 {
				continue
			}
			for i, f := range formats {
				var b bytes.Buffer
				w, err := f.encode(&b, level)
				if err != nil {
					t.Fatal(err)
				}
				w.Write(data[:len(data)/2])
				if fl, ok := w.(interface{ Flush() error }); ok && level%2 == 0 {
					fl.Flush() // an empty stored block
				}
				w.Write(data[len(data)/2:])
				if err := w.Close(); err != nil {
					t.Fatal(err)
				}
				in := b.Bytes()
				for _, limit := range []int{-1, len(data) / 2, len(data) - 1, len(data), 1 << 30} {
					same(t, i, in, limit)
				}
				// Behind other data, into a buffer of the exact size and into
				// a larger one, whose end stays as it is.
				for _, room := range []int{0, len(data), len(data) + 1000} {
					out := bytes.Repeat([]byte{0xee}, 6+room)
					copy(out, "before")
					got, err := f.decode(out[:6:6+room], in, 6+len(data))
					if err != nil || string(got[:6]) != "before" || !bytes.Equal(got[6:], data) {
						t.Fatalf("%s, %s level %d: %d bytes, %v", name, f.name, level, len(got), err)
					}
					if room > 0 && &got[0] != &out[0] {
						t.Fatalf("%s, %s level %d: a buffer with enough room was not used", name, f.name, level)
					}
					if tail := out[min(6+len(data), len(out)):]; !bytes.Equal(tail, bytes.Repeat([]byte{0xee}, len(tail))) {
						t.Fatalf("%s, %s level %d: written beyond the limit", name, f.name, level)
					}
				}
			}
		}
	}
}

// The length of a stream that other data follows, and the members of a gzip
// file, which can be many.
func TestWhatFollows(t *testing.T) {
	for name, data := range samples() {
		for _, level := range []int{0, 1, 6} {
			var f, g bytes.Buffer
			fw, _ := flate.NewWriter(&f, level)
			gw, _ := gzip.NewWriterLevel(&g, level)
			for _, w := range []io.WriteCloser{fw, gw} {
				w.Write(data)
				w.Close()
			}
			got, n, err := Inflate(nil, append(f.Bytes(), "after"...), len(data))
			if err != nil || n != f.Len() || !bytes.Equal(got, data) {
				t.Fatalf("%s level %d: %d bytes from %d of %d, %v", name, level, len(got), n, f.Len(), err)
			}
			for _, members := range []int{2, 5} {
				in, want := bytes.Repeat(g.Bytes(), members), bytes.Repeat(data, members)
				for _, limit := range []int{-1, len(want)} {
					if got, err := Gzip(nil, in, limit); err != nil || !bytes.Equal(got, want) {
						t.Fatalf("%s level %d: %d members: %d bytes, %v", name, level, members, len(got), err)
					}
				}
				if len(data) > 0 {
					if _, err := Gzip(nil, in, len(want)-1); err != ErrTooLong {
						t.Fatalf("%s level %d: %d members beyond the limit: %v", name, level, members, err)
					}
				}
				same(t, 1, append(in, "garbage after them"...), -1)
				same(t, 1, append(in, 0), -1)
			}
		}
	}
}

// damage cuts in or changes some of its bits, mostly near the start.
func damage(rng *rand.Rand, in []byte) []byte {
	if rng.IntN(3) == 0 {
		return in[:rng.IntN(len(in)+1)]
	}
	in = bytes.Clone(in)
	for range 1 + rng.IntN(3) {
		in[rng.IntN(1+rng.IntN(len(in)))] ^= 1 << rng.IntN(8)
	}
	return in
}

func TestDamaged(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, data := range samples() {
		for i, f := range formats {
			var b bytes.Buffer
			w, _ := f.encode(&b, rng.IntN(12)-2)
			w.Write(data)
			w.Close()
			for range 40 {
				limit := len(data)
				if rng.IntN(2) == 0 {
					limit = rng.IntN(2*len(data) + 2)
				}
				same(t, i, damage(rng, b.Bytes()), limit)
			}
		}
	}
	// Short random data is mostly a block with a code of its own, and random.
	for range 20000 {
		in := make([]byte, rng.IntN(60))
		for i := range in {
			in[i] = byte(rng.Uint32())
		}
		if len(in) > 0 && rng.IntN(2) == 0 {
			in[0] = in[0]&^7 | 5
		}
		same(t, 0, in, 1<<20)
	}
}

// bitWriter writes DEFLATE data by hand.
type bitWriter struct {
	out []byte
	n   int
}

func (w *bitWriter) bits(v uint32, n int) *bitWriter {
	for i := range n {
		if w.n%8 == 0 {
			w.out = append(w.out, 0)
		}
		w.out[w.n/8] |= byte(v>>i&1) << (w.n % 8)
		w.n++
	}
	return w
}

// code writes a Huffman code, whose first bit is the highest.
func (w *bitWriter) code(v uint32, n int) *bitWriter {
	for i := range n {
		w.bits(v>>(n-1-i)&1, 1)
	}
	return w
}

// dynamicBlock writes the header of a last block whose codes have the given
// lengths, each written as it is with a code of four bits.
func dynamicBlock(lit, dist []int) *bitWriter {
	w := new(bitWriter).bits(1, 1).bits(2, 2).bits(uint32(len(lit)-257), 5).bits(uint32(len(dist)-1), 5).bits(19-4, 4)
	for _, symbol := range preOrder {
		w.bits(map[bool]uint32{true: 4, false: 0}[symbol < 16], 3)
	}
	for _, l := range append(lit[:len(lit):len(lit)], dist...) {
		w.code(uint32(l), 4)
	}
	return w
}

// Codes that no compressor writes: with one symbol, with none, with lengths
// that need the largest tables, too many or too few codes, and symbols that
// have a code but no meaning.
func TestUnusualCodes(t *testing.T) {
	lengths := func(n int, set map[int]int) []int {
		out := make([]int, n)
		for symbol, l := range set {
			out[symbol] = l
		}
		return out
	}
	// chain gives n symbols the lengths 1, 2, 3, ..., n-1, n-1.
	chain := func(total, first, n int) []int {
		out := make([]int, total)
		for i := range n {
			out[first+i] = min(i+1, n-1)
		}
		return out
	}
	end := map[int]int{256: 1}
	for _, c := range []struct {
		name string
		in   *bitWriter
		want int // bytes, or -1 for an error
	}{
		{"only the end", dynamicBlock(lengths(257, end), []int{0}).bits(0, 1), 0},
		{"only the end, its other bit", dynamicBlock(lengths(257, end), []int{0}).bits(1, 1), -1},
		{"only the end, a code of two bits", dynamicBlock(lengths(257, map[int]int{256: 2}), []int{0}).bits(0, 2), -1},
		{"no end", dynamicBlock(lengths(257, map[int]int{0: 1, 1: 1}), []int{0}).bits(0, 20), -1},
		{"too many codes", dynamicBlock(lengths(257, map[int]int{0: 1, 1: 1, 256: 1}), []int{0}).bits(0, 20), -1},
		{"too few codes", dynamicBlock(lengths(257, map[int]int{0: 1, 256: 2}), []int{0}).bits(0, 20), -1},
		// 0, then 3 bytes from 1 back, then the end: codes 0, 11 and 10.
		{"one distance", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), []int{1}).code(0, 1).code(3, 2).bits(0, 1).code(2, 2), 4},
		{"one distance, its other bit", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), []int{1}).code(0, 1).code(3, 2).bits(1, 1).code(2, 2), -1},
		{"no distance", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), []int{0}).code(0, 1).code(3, 2).bits(0, 1).code(2, 2), -1},
		{"one distance of two bits", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), []int{2}).code(0, 1).code(3, 2).bits(0, 2).code(2, 2), -1},
		{"before the start", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), []int{0, 1}).code(0, 1).code(3, 2).bits(0, 1).code(2, 2), -1},
		// 15 bits for 254 and 256, whose codes are all ones but for the last bit.
		{"longest codes", dynamicBlock(chain(257, 241, 16), []int{0}).code(1<<15-2, 15).code(1<<15-1, 15), 1},
		{"longest distances", dynamicBlock(lengths(258, map[int]int{0: 1, 256: 2, 257: 2}), chain(16, 0, 16)).code(0, 1).code(3, 2).code(1<<15-1, 15).bits(0, 6).code(2, 2), -1},
		// The code without extra tables has symbols 286 and 287 and distances 30 and 31.
		{"length 286", new(bitWriter).bits(1, 1).bits(1, 2).code(0x30, 8).code(0xc6, 8).code(0, 5).code(0, 7), -1},
		{"length 285", new(bitWriter).bits(1, 1).bits(1, 2).code(0x30, 8).code(0xc5, 8).code(0, 5).code(0, 7), 259},
		{"distance 30", new(bitWriter).bits(1, 1).bits(1, 2).code(0x30, 8).code(1, 7).code(30, 5).code(0, 7), -1},
		{"block type 3", new(bitWriter).bits(1, 1).bits(3, 2), -1},
	} {
		got, n, err := Inflate(nil, c.in.out, -1)
		if (err != nil) != (c.want < 0) || err == nil && (len(got) != c.want || n != len(c.in.out)) {
			t.Errorf("%s: %d bytes, %v, want %d", c.name, len(got), err, c.want)
		}
		same(t, 0, c.in.out, -1)
		// The same with more input, so that it is decoded in the fast loop.
		same(t, 0, append(c.in.out, make([]byte, 100)...), 1000)
	}
	// The codes for 286 and 30 symbols that need the most table entries, 2340
	// and 400 (examples/enough.c of zlib finds them), and random ones.
	ofLengths := func(count ...int) (out []int) {
		for i, n := range count {
			out = append(out, slices.Repeat([]int{i + 1}, n)...)
		}
		return out
	}
	lit := ofLengths(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 101, 9, 9, 162)
	dist := ofLengths(1, 1, 1, 1, 1, 1, 0, 0, 1, 9, 9, 1, 1, 1, 2)
	rng := rand.New(rand.NewPCG(5, 6))
	for range 5000 {
		w := dynamicBlock(lit, dist)
		for range rng.IntN(40) {
			w.bits(rng.Uint32()|rng.Uint32(), 32) // long codes are mostly ones
		}
		same(t, 0, w.out, 5000)
		if rng.IntN(5) > 0 {
			lit, dist = randomCode(rng, 257+rng.IntN(30)), randomCode(rng, 1+rng.IntN(30))
		}
		rng.Shuffle(len(lit), func(i, j int) { lit[i], lit[j] = lit[j], lit[i] })
		rng.Shuffle(len(dist), func(i, j int) { dist[i], dist[j] = dist[j], dist[i] })
	}
}

// randomCode returns the lengths of a complete code for some of n symbols.
func randomCode(rng *rand.Rand, n int) []int {
	leaves := []int{1, 1}
	for size := 2 + rng.IntN(max(n-1, 1)); len(leaves) < min(size, n); {
		i := rng.IntN(len(leaves))
		if rng.IntN(3) > 0 {
			i = len(leaves) - 1 // long codes
		}
		if leaves[i] == maxCodeBits {
			i = rng.IntN(len(leaves))
		}
		if leaves[i] < maxCodeBits {
			leaves[i]++
			leaves = append(leaves, leaves[i])
		}
	}
	return append(leaves, make([]int, max(n-len(leaves), 0))...)[:n]
}

// Headers with the optional fields, whole and damaged.
func TestHeaders(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	name := func(n int) []byte { return append(bytes.Repeat([]byte{'x'}, n), 0) }
	for flags := range 256 {
		for _, n := range []int{0, 5, 510, 511, 512, 600} {
			var b bytes.Buffer
			w := gzip.NewWriter(&b)
			w.Write([]byte("data"))
			w.Close()
			in := append(b.Bytes()[:3:3], byte(flags), 0, 0, 0, 0, 0, 0)
			if flags&4 != 0 {
				in = append(binary.LittleEndian.AppendUint16(in, uint16(n)), name(n)[:n]...)
			}
			if flags&8 != 0 {
				in = append(in, name(n)...)
			}
			if flags&16 != 0 {
				in = append(in, name(n/2)...)
			}
			if flags&2 != 0 {
				in = binary.LittleEndian.AppendUint16(in, uint16(crc32.ChecksumIEEE(in)))
			}
			in = append(in, b.Bytes()[10:]...)
			same(t, 1, in, -1)
			for range 5 {
				same(t, 1, damage(rng, in), -1)
			}
		}
	}
	var b bytes.Buffer
	w := zlib.NewWriter(&b)
	w.Write([]byte("data"))
	w.Close()
	for h := range 1 << 16 {
		in := bytes.Clone(b.Bytes())
		binary.BigEndian.PutUint16(in, uint16(h))
		same(t, 2, in, -1)
	}
	// A preset dictionary is refused unless it is the empty one.
	for _, id := range []uint32{0, 1, 2} {
		in := append(binary.BigEndian.AppendUint32([]byte{0x78, 0x20}, id), b.Bytes()[2:]...)
		_, err := Zlib(nil, in, -1)
		if wrong := id != 1; wrong != errors.Is(err, zlib.ErrDictionary) {
			t.Errorf("dictionary %d: %v", id, err)
		}
		same(t, 2, in, -1)
	}
}

func FuzzInflate(f *testing.F) {
	for name, data := range samples() {
		if len(data) > 1000 {
			continue
		}
		for i := range formats {
			var b bytes.Buffer
			w, _ := formats[i].encode(&b, len(name)%12-2)
			w.Write(data)
			w.Close()
			f.Add(b.Bytes(), uint16(len(data)))
		}
	}
	f.Fuzz(func(t *testing.T, in []byte, limit uint16) {
		for i := range formats {
			same(t, i, in, int(limit))
			same(t, i, in, 1<<20)
		}
	})
}

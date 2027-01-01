package zarr

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"unicode/utf8"
)

// Core Zarr v3 codecs: bytes, vlen-utf8 / vlen-bytes and transpose.

func init() {
	RegisterCodec("bytes", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Endian *string `json:"endian"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		big := false
		if c.Endian != nil {
			switch *c.Endian {
			case "big":
				big = true
			case "little":
			default:
				return nil, fmt.Errorf("invalid endian %q", *c.Endian)
			}
		}
		return newBytesSerializer(in, big)
	})
	vlen := func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		if !in.DataType.Variable() {
			return nil, fmt.Errorf("vlen codecs need a variable-length data type, not %s", in.DataType.Name)
		}
		return vlenCodec{}, nil
	}
	for _, name := range []string{"vlen-utf8", "vlen-bytes", "numcodecs.vlen-utf8", "numcodecs.vlen-bytes"} {
		RegisterCodec(name, vlen)
	}
	RegisterCodec("transpose", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Order json.RawMessage `json:"order"`
		}
		if err := json.Unmarshal(cfg, &c); err != nil {
			return nil, err
		}
		var order []int
		var named string
		if json.Unmarshal(c.Order, &order) != nil {
			if json.Unmarshal(c.Order, &named) != nil || (named != "C" && named != "F") {
				return nil, fmt.Errorf("invalid transpose order %s", c.Order)
			}
		}
		t := &transposeCodec{order: order, fortran: named == "F"}
		if in.Shape != nil {
			if _, err := t.perm(len(in.Shape)); err != nil {
				return nil, err
			}
		}
		return t, nil
	})
}

// ---------------------------------------------------------------------------
// bytes

type bytesCodec struct{ big bool }

func newBytesSerializer(in ChunkSpec, big bool) (ArrayToBytesCodec, error) {
	if in.DataType.Variable() {
		return nil, fmt.Errorf("zarr: the bytes codec cannot encode variable-length %s data", in.DataType.Name)
	}
	return &bytesCodec{big: big}, nil
}

func (b *bytesCodec) Decode(_ context.Context, in []byte, spec ChunkSpec) (*NDArray, error) {
	return b.decode(in, spec, false, false)
}

// decode keeps in as the array's data if owned is true: in is a buffer no
// one else holds, such as a decompressor's output. Otherwise in may be a
// stored value (a cache entry, a checksum codec's sub-slice), never to be
// handed out as mutable array data, and it is copied, unless view is true
// (the array is only read) and there are no bytes to swap.
func (b *bytesCodec) decode(in []byte, spec ChunkSpec, owned, view bool) (*NDArray, error) {
	want := numElements(spec.Shape) * uint64(spec.DataType.Size)
	if uint64(len(in)) != want {
		return nil, fmt.Errorf("zarr: decoded chunk has %d bytes, expected %d", len(in), want)
	}
	swap := b.big && len(spec.DataType.swapUnits()) > 0
	if !owned && (swap || !view) {
		in = slices.Clone(in)
	}
	if swap {
		swapInPlace(spec.DataType, in)
	}
	return &NDArray{Shape: spec.Shape, DataType: spec.DataType, Data: in}, nil
}

func (b *bytesCodec) Encode(_ context.Context, a *NDArray, spec ChunkSpec) ([]byte, error) {
	if b.big {
		return byteSwap(spec.DataType, a.Data), nil
	}
	return a.Data, nil
}

func (b *bytesCodec) encodedSize(spec ChunkSpec) (int, bool) {
	return int(numElements(spec.Shape)) * spec.DataType.Size, true
}

// ---------------------------------------------------------------------------
// vlen-utf8 / vlen-bytes: a uint32 item count followed by (uint32 length,
// bytes) per item, all little-endian. A count or length that does not fit is
// refused. numcodecs 0.17.1 cuts it off, so the chunk reads as other items.

type vlenCodec struct{ maxBytes int }

// sharedItems is how many bytes of decoded items share one allocation. A longer
// item has its own.
const sharedItems = 4 << 10

func (v vlenCodec) Decode(_ context.Context, in []byte, spec ChunkSpec) (*NDArray, error) {
	if v.maxBytes > 0 && len(in) > v.maxBytes {
		return nil, fmt.Errorf("%w: %d-byte vlen chunk exceeds MaxVlenChunkBytes %d", ErrChunkTooLarge, len(in), v.maxBytes)
	}
	if len(in) < 4 {
		return nil, fmt.Errorf("zarr: vlen chunk too short")
	}
	n := uint64(binary.LittleEndian.Uint32(in))
	if want := numElements(spec.Shape); n != want {
		return nil, fmt.Errorf("zarr: vlen chunk has %d items, expected %d", n, want)
	}
	if n > uint64(len(in)-4)/4 { // each item has a length
		return nil, fmt.Errorf("zarr: truncated vlen chunk")
	}
	strs := make([]string, n)
	in = in[4:]
	for i := 0; i < len(strs); {
		// The next end bytes hold items i to j-1 with their lengths. One copy of
		// them all takes far less time than one of each item. It is small, so
		// that an item that a caller keeps does not keep much else.
		end, j := 0, i
		for ; j < len(strs); j++ {
			if end+4 > len(in) {
				return nil, fmt.Errorf("zarr: truncated vlen chunk")
			}
			l := int(binary.LittleEndian.Uint32(in[end:]))
			if l < 0 || l > len(in)-end-4 {
				return nil, fmt.Errorf("zarr: truncated vlen chunk")
			}
			if j > i && end+4+l > sharedItems {
				break
			}
			end += 4 + l
		}
		shared := string(in[:end])
		for pos := 0; i < j; i++ {
			l := int(binary.LittleEndian.Uint32(in[pos:]))
			strs[i] = shared[pos+4 : pos+4+l]
			pos += 4 + l
		}
		in = in[end:]
	}
	return &NDArray{Shape: spec.Shape, DataType: spec.DataType, Strings: strs}, nil
}

func (vlenCodec) Encode(_ context.Context, a *NDArray, spec ChunkSpec) ([]byte, error) {
	if n := len(a.Strings); uint64(n) > math.MaxUint32 {
		return nil, fmt.Errorf("zarr: vlen chunk of %d items exceeds the limit of %d", n, uint32(math.MaxUint32))
	}
	size := 4
	for _, s := range a.Strings {
		if uint64(len(s)) > math.MaxUint32 {
			return nil, fmt.Errorf("zarr: vlen item of %d bytes exceeds the limit of %d", len(s), uint32(math.MaxUint32))
		}
		size += 4 + len(s)
	}
	out := make([]byte, 0, size)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(a.Strings)))
	for _, s := range a.Strings {
		if spec.DataType.Kind == KindString && !utf8.ValidString(s) {
			return nil, fmt.Errorf("%w: string %q", ErrNotUTF8, s)
		}
		out = binary.LittleEndian.AppendUint32(out, uint32(len(s)))
		out = append(out, s...)
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// transpose

type transposeCodec struct {
	order   []int
	fortran bool
}

func (t *transposeCodec) perm(n int) ([]int, error) {
	if t.order == nil {
		p := make([]int, n)
		for i := range p {
			p[i] = i
			if t.fortran {
				p[i] = n - 1 - i
			}
		}
		return p, nil
	}
	if len(t.order) != n {
		return nil, fmt.Errorf("zarr: transpose order has %d entries for %d dimensions", len(t.order), n)
	}
	seen := make([]bool, n)
	for _, o := range t.order {
		if o < 0 || o >= n || seen[o] {
			return nil, fmt.Errorf("zarr: invalid transpose order %v", t.order)
		}
		seen[o] = true
	}
	return t.order, nil
}

func (t *transposeCodec) Resolve(in ChunkSpec) (ChunkSpec, error) {
	p, err := t.perm(len(in.Shape))
	if err != nil {
		return in, err
	}
	out := make([]uint64, len(in.Shape))
	for i, o := range p {
		out[i] = in.Shape[o]
	}
	return in.withShape(out), nil
}

func (t *transposeCodec) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	p, err := t.perm(len(a.Shape))
	if err != nil {
		return nil, err
	}
	return permute(a, p), nil
}

func (t *transposeCodec) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	p, err := t.perm(len(in.Shape))
	if err != nil {
		return nil, err
	}
	inv := make([]int, len(p))
	for i, o := range p {
		inv[o] = i
	}
	out := permute(&NDArray{Shape: a.Shape, DataType: in.DataType, Data: a.Data, Strings: a.Strings}, inv)
	return out, nil
}

// permute returns a transposed so that output dimension i is input
// dimension p[i] (numpy's a.transpose(p)).
func permute(a *NDArray, p []int) *NDArray {
	shape := make([]uint64, len(p))
	for i, o := range p {
		shape[i] = a.Shape[o]
	}
	out := &NDArray{Shape: shape, DataType: a.DataType}
	from, to := stridesOf(a.Shape), stridesOf(shape)
	axes := make([]axis, len(p))
	for i, o := range p {
		axes[i] = axis{shape[i], from[o], to[i]}
	}
	if a.DataType.Variable() {
		out.Strings = make([]string, len(a.Strings))
		copyAxes(out.Strings, a.Strings, 1, axes)
	} else {
		out.Data = make([]byte, len(a.Data))
		copyAxes(out.Data, a.Data, uint64(a.DataType.Size), axes)
	}
	return out
}

// axis is a dimension of n elements. In the source of a copy they are from
// elements apart, and in its destination to elements.
type axis struct{ n, from, to uint64 }

// copyAxes copies the elements at all positions along the axes from src to
// dst, which holds them in C order. An element is size values of T.
func copyAxes[T any](dst, src []T, size uint64, axes []axis) {
	k := 0
	for _, x := range axes {
		if x.n == 0 {
			return
		}
		x.from, x.to = x.from*size, x.to*size
		if k > 0 && axes[k-1].from == x.n*x.from { // neighbours in src, too: one axis
			k--
			x.n *= axes[k].n
		}
		if x.n > 1 {
			axes[k] = x
			k++
		}
	}
	if k > 0 && axes[k-1].from == size { // one after another in both: one element
		k--
		size *= axes[k].n
	}
	copyBlock(dst, src, size, axes[:k])
}

// copyBlock copies a block of elements, whose axes may have any order. It
// halves a large block along the axis that reaches farthest in both arrays, so
// that the cache lines of both are used up before they are dropped.
func copyBlock[T any](dst, src []T, size uint64, axes []axis) {
	if len(axes) == 0 {
		copy(dst[:size], src[:size])
		return
	}
	reach := func(x axis) uint64 { return (x.n - 1) * min(x.from, x.to) }
	total, far, long := uint64(1), 0, 0
	for i, x := range axes {
		total *= x.n
		if reach(x) > reach(axes[far]) {
			far = i
		}
		if x.n > axes[long].n {
			long = i
		}
	}
	if x := axes[far]; total > 64*64 && x.n > 1 {
		half := x.n / 2
		axes[far].n = half
		copyBlock(dst, src, size, axes)
		axes[far].n = x.n - half
		copyBlock(dst[half*x.to:], src[half*x.from:], size, axes)
		axes[far].n = x.n
		return
	}
	axes[0], axes[long] = axes[long], axes[0]
	copyRuns(dst, src, size, axes[0], axes[1:])
	axes[0], axes[long] = axes[long], axes[0]
}

// copyRuns copies the elements along run at all positions along the others.
func copyRuns[T any](dst, src []T, size uint64, run axis, others []axis) {
	if len(others) > 0 {
		for i := range others[0].n {
			copyRuns(dst[i*others[0].to:], src[i*others[0].from:], size, run, others[1:])
		}
		return
	}
	var d, s uint64
	switch size {
	case 1:
		for range run.n {
			dst[d] = src[s]
			d, s = d+run.to, s+run.from
		}
	case 2:
		for range run.n {
			*(*[2]T)(dst[d:]) = *(*[2]T)(src[s:])
			d, s = d+run.to, s+run.from
		}
	case 4:
		for range run.n {
			*(*[4]T)(dst[d:]) = *(*[4]T)(src[s:])
			d, s = d+run.to, s+run.from
		}
	case 8:
		for range run.n {
			*(*[8]T)(dst[d:]) = *(*[8]T)(src[s:])
			d, s = d+run.to, s+run.from
		}
	case 16:
		for range run.n {
			*(*[16]T)(dst[d:]) = *(*[16]T)(src[s:])
			d, s = d+run.to, s+run.from
		}
	default:
		for range run.n {
			copy(dst[d:d+size], src[s:s+size])
			d, s = d+run.to, s+run.from
		}
	}
}

func stridesOf(shape []uint64) []uint64 {
	st := make([]uint64, len(shape))
	acc := uint64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		st[i] = acc
		acc *= shape[i]
	}
	return st
}

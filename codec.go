package zarr

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
)

// CodecSpec is one entry of a codecs list: a codec name and its JSON
// configuration. For Zarr v2 filters and compressors, Name is the
// numcodecs id and Configuration the whole numcodecs config object.
type CodecSpec struct {
	Name          string
	Configuration json.RawMessage
}

func (c *CodecSpec) UnmarshalJSON(b []byte) error {
	var name string
	if json.Unmarshal(b, &name) == nil {
		c.Name, c.Configuration = name, nil
		return nil
	}
	var obj struct {
		Name          string          `json:"name"`
		Configuration json.RawMessage `json:"configuration"`
	}
	if err := json.Unmarshal(b, &obj); err != nil {
		return err
	}
	c.Name, c.Configuration = obj.Name, obj.Configuration
	return nil
}

func (c CodecSpec) MarshalJSON() ([]byte, error) { return marshalPython(c.json(), -1) }

func (c CodecSpec) json() any {
	obj := jsonObject{{"name", c.Name}}
	if len(c.Configuration) > 0 {
		obj = append(obj, jsonMember{"configuration", c.Configuration})
	}
	return obj
}

// Codec builds a CodecSpec from a name and configuration. A nil config is
// written as {} (zarr-python requires a configuration for numcodecs.*).
// Configuration keys are written in sorted order; use CodecJSON to control
// the exact JSON.
func Codec(name string, config map[string]any) CodecSpec {
	if config == nil {
		config = map[string]any{}
	}
	return CodecSpec{Name: name, Configuration: marshalConfig(config)}
}

// CodecJSON builds a CodecSpec from a name and raw JSON configuration
// (nil for none).
func CodecJSON(name string, config string) CodecSpec {
	c := CodecSpec{Name: name}
	if config != "" {
		c.Configuration = json.RawMessage(config)
	}
	return c
}

// ChunkSpec describes chunk data at one stage of a codec pipeline.
type ChunkSpec struct {
	Shape    []uint64
	DataType DataType
	// FillValue is a 0-d array holding the fill value at this stage.
	FillValue *NDArray

	// fillFrom is the value FillValue was converted from, in its own data
	// type, behind numcodecs filters (see keepFill); nil elsewhere.
	fillFrom *NDArray
	// filterFill has numcodecs filters transform the fill value instead (see
	// resolveFill).
	filterFill bool

	bigEndian bool // Zarr v2: the dtype's stored byte order
	v2        bool // building a Zarr v2 pipeline
}

func (s ChunkSpec) fill() fillValue { return fillOf(s.FillValue) }

// isFill reports whether every element of a, a chunk s describes, equals the
// fill value. One that was converted has to equal the original by value, as
// for zarr-python: no integer equals a fill value of 0.5 or NaN. Nor does a
// number equal a time: zarr-python cannot turn NaT, or most other times, into
// the integers of a missing inner chunk.
func (s ChunkSpec) isFill(a *NDArray) bool {
	if s.fillFrom != nil {
		if k := s.fillFrom.DataType.Kind; k != s.DataType.Kind && (k == KindDatetime || k == KindTimedelta) {
			return false
		}
		from, to := readNumeric(s.fillFrom.DataType, s.fillFrom.Data), readNumeric(s.DataType, s.FillValue.Data)
		if !numericEqual(from, to) && !(math.IsNaN(from.float()) && math.IsNaN(to.float())) {
			return false
		}
	}
	return isFill(a, s.fill())
}

func (s ChunkSpec) withShape(shape []uint64) ChunkSpec {
	s.Shape = shape
	return s
}

// ArrayToArrayCodec transforms an array into another array (transpose,
// delta, scale_offset, ...).
type ArrayToArrayCodec interface {
	// Resolve returns the shape, data type and fill value of the encoded
	// representation of chunks described by in.
	Resolve(in ChunkSpec) (ChunkSpec, error)
	// Encode transforms a chunk described by in.
	Encode(ctx context.Context, a *NDArray, in ChunkSpec) (*NDArray, error)
	// Decode reverses Encode, producing a chunk described by in.
	Decode(ctx context.Context, a *NDArray, in ChunkSpec) (*NDArray, error)
}

// ArrayToBytesCodec serializes an array (bytes, vlen-utf8,
// sharding_indexed, ...). Each pipeline has exactly one.
type ArrayToBytesCodec interface {
	Encode(ctx context.Context, a *NDArray, in ChunkSpec) ([]byte, error)
	Decode(ctx context.Context, b []byte, in ChunkSpec) (*NDArray, error)
}

// BytesCodec is a bytes-to-bytes codec (compressor, checksum, ...). Codecs
// that can also encode implement BytesEncoder.
type BytesCodec interface {
	Decode(in []byte) ([]byte, error)
}

// BytesEncoder is implemented by bytes-to-bytes codecs that can encode,
// which writing arrays requires.
type BytesEncoder interface {
	Encode(in []byte) ([]byte, error)
}

// BytesToBytesCodec is a bytes-to-bytes codec that can encode and decode.
type BytesToBytesCodec interface {
	BytesCodec
	BytesEncoder
}

// EncodedSizer is implemented by codecs whose output size depends only on
// their input size (checksums, ...). Codecs in a sharding index pipeline
// must have a fixed size.
type EncodedSizer interface {
	EncodedSize(inputSize int) int
}

// BytesCodecFunc adapts a decoding function to BytesCodec.
type BytesCodecFunc func(in []byte) ([]byte, error)

// Decode implements BytesCodec.
func (f BytesCodecFunc) Decode(in []byte) ([]byte, error) { return f(in) }

// CodecFactory builds a codec from its JSON configuration. in describes
// the chunks the codec receives when encoding (its data type matters for
// e.g. blosc's typesize). It returns an ArrayToArrayCodec,
// ArrayToBytesCodec or BytesCodec, which must be safe for concurrent use:
// arrays code several chunks at once.
type CodecFactory func(config json.RawMessage, in ChunkSpec) (any, error)

// BytesCodecFactory builds a bytes-to-bytes codec from its JSON
// configuration. elemSize is the size in bytes of the array's elements at
// that pipeline stage.
type BytesCodecFactory func(config json.RawMessage, elemSize int) (BytesCodec, error)

var (
	registryMu sync.RWMutex
	registry   = map[string]CodecFactory{}
)

// RegisterCodec makes a codec of any kind available by name, replacing
// any existing codec with that name. Names of numcodecs codecs used by
// Zarr v2 arrays are looked up as "numcodecs.<id>", then "<id>".
func RegisterCodec(name string, f CodecFactory) {
	registryMu.Lock()
	defer registryMu.Unlock()
	registry[name] = f
}

// RegisterBytesCodec makes a bytes-to-bytes codec available by name.
func RegisterBytesCodec(name string, f BytesCodecFactory) {
	RegisterCodec(name, func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		return f(cfg, in.DataType.Size)
	})
}

func lookupCodec(name string) (CodecFactory, bool) {
	registryMu.RLock()
	defer registryMu.RUnlock()
	f, ok := registry[name]
	return f, ok
}

// newCodec instantiates a codec; v2 looks up numcodecs ids.
func newCodec(s CodecSpec, in ChunkSpec, v2 bool) (any, error) {
	in.v2 = v2
	f, ok := lookupCodec(s.Name)
	if v2 {
		if g, ok2 := lookupCodec("numcodecs." + s.Name); ok2 {
			f, ok = g, true
		}
	}
	if !ok {
		return nil, fmt.Errorf("%w: codec %q", ErrUnsupported, s.Name)
	}
	c, err := f(s.Configuration, in)
	if err != nil {
		return nil, fmt.Errorf("zarr: codec %q: %w", s.Name, err)
	}
	switch c.(type) {
	case ArrayToArrayCodec, ArrayToBytesCodec, BytesCodec:
		return c, nil
	}
	return nil, fmt.Errorf("zarr: codec %q has an unknown kind %T", s.Name, c)
}

// NewCodec instantiates a registered codec for chunks described by in. It
// returns an ArrayToArrayCodec, ArrayToBytesCodec or BytesCodec.
func NewCodec(spec CodecSpec, in ChunkSpec) (any, error) {
	if in.FillValue == nil && !in.DataType.Variable() && in.DataType.Kind != 0 {
		in.FillValue = fillValue{fixed: make([]byte, in.DataType.Size)}.ndarray(in.DataType)
	}
	return newCodec(spec, in, false)
}

// parseConfig decodes a codec configuration. Numbers in it may be
// Python's bare NaN, Infinity and -Infinity, which reach json.RawMessage
// and json.Number fields as written; a float64 field refuses them.
func parseConfig(cfg json.RawMessage, v any) error {
	if len(cfg) == 0 || string(cfg) == "null" {
		return nil
	}
	return unmarshalPython(cfg, v)
}

// ---------------------------------------------------------------------------
// Pipelines

// pipeline is a codec chain: array-to-array codecs, one array-to-bytes
// codec and bytes-to-bytes codecs.
type pipeline struct {
	aa []ArrayToArrayCodec
	ab ArrayToBytesCodec
	bb []BytesCodec
	// specs are the codecs' names, for error messages.
	names []string
}

// buildPipeline instantiates and orders codecs for chunks described by in.
// For Zarr v2 (v2 true), names are numcodecs ids and the bytes codec is
// implied; array codecs after bytes codecs work on the bytes reinterpreted
// as the current data type, as numcodecs does (see filterOnBytes).
func buildPipeline(specs []CodecSpec, in ChunkSpec, v2 bool) (*pipeline, error) {
	p := &pipeline{}
	cur := in
	cur.bigEndian = v2 && in.bigEndian
	for _, s := range specs {
		c, err := newCodec(s, cur, v2)
		if err != nil {
			return nil, err
		}
		switch c := c.(type) {
		case ArrayToArrayCodec:
			if p.ab != nil {
				if _, implied := p.ab.(*bytesCodec); !v2 || !implied || len(p.bb) == 0 {
					return nil, fmt.Errorf("zarr: array-to-array codec %q after the array-to-bytes codec", s.Name)
				}
				f, next, err := newFilterOnBytes(c, cur)
				if err != nil {
					return nil, fmt.Errorf("zarr: codec %q after a bytes-to-bytes codec: %w", s.Name, err)
				}
				p.bb = append(p.bb, f)
				cur = next
				break
			}
			p.aa = append(p.aa, c)
			big := v2 && outputBigEndian(c, cur)
			if cur, err = c.Resolve(cur); err != nil {
				return nil, fmt.Errorf("zarr: codec %q: %w", s.Name, err)
			}
			cur.bigEndian = big
		case ArrayToBytesCodec:
			if p.ab != nil {
				return nil, fmt.Errorf("zarr: more than one array-to-bytes codec (%q)", s.Name)
			}
			if len(p.bb) > 0 {
				return nil, fmt.Errorf("zarr: array-to-bytes codec %q after a bytes-to-bytes codec", s.Name)
			}
			p.ab = c
		case BytesCodec:
			if p.ab == nil {
				// The bytes codec is implied when missing (single-byte
				// types written by older tools, and Zarr v2).
				if p.ab, err = newBytesSerializer(cur, cur.bigEndian); err != nil {
					return nil, err
				}
				p.names = append(p.names, "bytes")
			}
			p.bb = append(p.bb, c)
		}
		p.names = append(p.names, s.Name)
	}
	if p.ab == nil {
		ab, err := newBytesSerializer(cur, cur.bigEndian)
		if err != nil {
			return nil, err
		}
		p.ab = ab
		p.names = append(p.names, "bytes")
	}
	return p, nil
}

// resolveFill calls build with in, which describes an array's chunks, and
// returns its result and the spec it succeeded with.
//
// Behind a numcodecs filter, scale_offset and cast_value can refuse the
// array's fill value though they take the filtered data: 1000 is no uint8,
// but 0 is, which fixedscaleoffset with that offset makes of it. zarr-python
// refuses such an array. zarr-go up to v0.3.1 passed the fill value through
// the filters too, and for these arrays it still does: they stay readable.
func resolveFill[T any](in ChunkSpec, build func(ChunkSpec) (T, error)) (T, ChunkSpec, error) {
	out, err := build(in)
	if err != nil {
		filtered := in
		filtered.filterFill = true
		if out, err := build(filtered); err == nil {
			return out, filtered, nil
		}
	}
	return out, in, err
}

// filterOnBytes runs a Zarr v2 array filter that follows a bytes filter
// (delta after shuffle) as numcodecs does: on the bytes taken as a flat
// array of the data type the filters before it produced, in their byte
// order. Its output is serialized the same way, in the byte order of its
// output data type. Filters that change the number of elements
// (packbits) are refused there, as decoding could not tell how many to
// produce.
type filterOnBytes struct {
	codec         ArrayToArrayCodec
	in, out       DataType
	inBig, outBig bool
}

// newFilterOnBytes wraps codec c, built for chunks described by cur. It also
// returns the spec of its output.
func newFilterOnBytes(c ArrayToArrayCodec, cur ChunkSpec) (*filterOnBytes, ChunkSpec, error) {
	if cur.DataType.Variable() || cur.DataType.Size == 0 {
		return nil, cur, fmt.Errorf("cannot take the bytes as %s data", cur.DataType.Name)
	}
	in := ChunkSpec{Shape: []uint64{3}, DataType: cur.DataType, bigEndian: cur.bigEndian, v2: true}
	out, err := c.Resolve(in)
	if err != nil {
		return nil, cur, err
	}
	if !slices.Equal(out.Shape, in.Shape) || out.DataType.Variable() || out.DataType.Size == 0 {
		return nil, cur, fmt.Errorf("its output is not one fixed-size element per input element")
	}
	f := &filterOnBytes{codec: c, in: cur.DataType, out: out.DataType, inBig: cur.bigEndian, outBig: outputBigEndian(c, cur)}
	next := cur
	next.DataType, next.bigEndian, next.FillValue = f.out, f.outBig, nil
	return f, next, nil
}

// spec describes n elements entering the filter.
func (f *filterOnBytes) spec(n int) ChunkSpec {
	return ChunkSpec{Shape: []uint64{uint64(n)}, DataType: f.in, bigEndian: f.inBig, v2: true}
}

// EncodedSize implements EncodedSizer.
func (f *filterOnBytes) EncodedSize(n int) int { return n / f.in.Size * f.out.Size }

func (f *filterOnBytes) Encode(b []byte) ([]byte, error) {
	if len(b)%f.in.Size != 0 {
		return nil, fmt.Errorf("zarr: %d bytes are not whole %s elements", len(b), f.in.Name)
	}
	in := f.spec(len(b) / f.in.Size)
	if f.inBig {
		b = byteSwap(f.in, b)
	}
	out, err := f.codec.Encode(context.Background(), &NDArray{Shape: in.Shape, DataType: f.in, Data: b}, in)
	if err != nil {
		return nil, err
	}
	if len(out.Data) != len(b)/f.in.Size*f.out.Size {
		return nil, fmt.Errorf("zarr: filter encoded %d bytes, expected %d", len(out.Data), len(b)/f.in.Size*f.out.Size)
	}
	if f.outBig {
		return byteSwap(f.out, out.Data), nil
	}
	return out.Data, nil
}

func (f *filterOnBytes) Decode(b []byte) ([]byte, error) {
	if len(b)%f.out.Size != 0 {
		return nil, fmt.Errorf("zarr: %d bytes are not whole %s elements", len(b), f.out.Name)
	}
	n := len(b) / f.out.Size
	data := slices.Clone(b) // b may be a stored value
	if f.outBig {
		swapInPlace(f.out, data)
	}
	a, err := f.codec.Decode(context.Background(), &NDArray{Shape: []uint64{uint64(n)}, DataType: f.out, Data: data}, f.spec(n))
	if err != nil {
		return nil, err
	}
	if len(a.Data) != n*f.in.Size {
		return nil, fmt.Errorf("zarr: filter decoded %d bytes, expected %d", len(a.Data), n*f.in.Size)
	}
	if f.inBig {
		return byteSwap(f.in, a.Data), nil
	}
	return a.Data, nil
}

// byteOrderer is implemented by Zarr v2 filters whose output data type
// names a byte order (numcodecs "astype" strings such as ">i2").
type byteOrderer interface {
	outputBigEndian() bool
}

// outputBigEndian returns the byte order in which numcodecs leaves the
// output of the Zarr v2 filter c for chunks described by in: that of the
// output data type it is configured with, little-endian if that has no mark
// ("i4"), else that of its input.
func outputBigEndian(c ArrayToArrayCodec, in ChunkSpec) bool {
	if bo, ok := c.(byteOrderer); ok {
		return bo.outputBigEndian()
	}
	return in.bigEndian
}

// resolve returns the chunk spec entering each array-to-array codec and,
// last, the array-to-bytes codec.
func (p *pipeline) resolve(in ChunkSpec) ([]ChunkSpec, error) {
	specs := make([]ChunkSpec, len(p.aa)+1)
	specs[0] = in
	for i, c := range p.aa {
		var err error
		if specs[i+1], err = c.Resolve(specs[i]); err != nil {
			return nil, err
		}
	}
	return specs, nil
}

// decode decodes a chunk into an array that belongs to the caller alone.
func (p *pipeline) decode(ctx context.Context, data []byte, in ChunkSpec) (*NDArray, error) {
	return p.decodeChunk(ctx, data, in, false, nil)
}

// view decodes a chunk for a caller that only copies from it. The array may
// share memory with data, which may be a stored value: nothing may change it.
func (p *pipeline) view(ctx context.Context, data []byte, in ChunkSpec) (*NDArray, error) {
	return p.decodeChunk(ctx, data, in, true, nil)
}

// decodeChunk is decode or, if view is true, view. If the chunk is a shard,
// coding says how many of its inner chunks are decoded at once (see each).
func (p *pipeline) decodeChunk(ctx context.Context, data []byte, in ChunkSpec, view bool, coding limiter) (*NDArray, error) {
	specs, err := p.resolve(in)
	if err != nil {
		return nil, err
	}
	var buf [4]int
	limits, err := p.decodeLimits(buf[:0], specs[len(p.aa)], len(data))
	if err != nil {
		return nil, err
	}
	// data may be shared (a stored value, a cache entry, part of a
	// shard); a decompressor's output is not, and need not be copied.
	owned := false
	for i := len(p.bb) - 1; i >= 0; i-- {
		if data, err = decodeAtMost(p.bb[i], data, limits[i]); err != nil {
			return nil, err
		}
		owned = decodesOwned(p.bb[i], owned)
	}
	var a *NDArray
	switch ab := p.ab.(type) {
	case *bytesCodec:
		// Array-to-array codecs may work in place, so they get a copy.
		a, err = ab.decode(data, specs[len(p.aa)], owned, view && len(p.aa) == 0)
	case *shardingCodec:
		a, err = ab.decode(ctx, data, specs[len(p.aa)], coding)
	default:
		a, err = ab.Decode(ctx, data, specs[len(p.aa)])
	}
	if err != nil {
		return nil, err
	}
	if a, err = p.decodeArray(ctx, a, specs); err != nil {
		return nil, err
	}
	if err := a.validate(); err != nil {
		return nil, fmt.Errorf("zarr: decoded chunk: %w", err)
	}
	a.Shape, a.DataType = in.Shape, in.DataType
	return a, nil
}

// decodeArray undoes the array-to-array codecs. specs are those of resolve.
func (p *pipeline) decodeArray(ctx context.Context, a *NDArray, specs []ChunkSpec) (*NDArray, error) {
	var err error
	for i := len(p.aa) - 1; i >= 0; i-- {
		if a, err = p.aa[i].Decode(ctx, a, specs[i]); err != nil {
			return nil, err
		}
	}
	return a, nil
}

// decodesOwned reports whether the output of c's Decode belongs to the
// caller alone, given whether its input did. The built-in codecs return a
// new buffer (compressors) or their input or part of it (checksums,
// shuffle); other codecs might return a buffer they keep.
func decodesOwned(c BytesCodec, inputOwned bool) bool {
	switch c := c.(type) {
	case bytesFuncs:
		return c.fresh || inputOwned
	case sizedBytesFuncs:
		return c.fresh || inputOwned
	}
	return false
}

func (p *pipeline) encode(ctx context.Context, a *NDArray, in ChunkSpec) ([]byte, error) {
	return p.encodeChunk(ctx, a, in, nil)
}

// encodeChunk is encode. If the chunk is a shard, coding says how many of its
// inner chunks are encoded at once (see each).
func (p *pipeline) encodeChunk(ctx context.Context, a *NDArray, in ChunkSpec, coding limiter) ([]byte, error) {
	specs, err := p.resolve(in)
	if err != nil {
		return nil, err
	}
	for i, c := range p.aa {
		if a, err = c.Encode(ctx, a, specs[i]); err != nil {
			return nil, err
		}
	}
	sc := p.shard()
	var out []byte
	if sc != nil {
		out, err = sc.encode(ctx, a, specs[len(p.aa)], coding)
	} else {
		out, err = p.ab.Encode(ctx, a, specs[len(p.aa)])
	}
	if err != nil {
		return nil, err
	}
	if sc != nil && out == nil {
		// Every inner chunk holds the shard's fill value. If that decodes to
		// the fill value of in, the shard is no chunk at all (zarr-python's
		// None), not one for the codecs after it to encode. Otherwise (delta
		// encodes 5, 10, 15 as 5, 5, 5) an absent chunk would lose the data,
		// as it does in zarr-python: store a shard without inner chunks.
		last := specs[len(p.aa)]
		if a, err = p.decodeArray(ctx, newFilled(last.Shape, last.DataType, last.fill()), specs); err != nil || in.isFill(a) {
			return nil, err
		}
		if out, err = sc.emptyShard(ctx, last.Shape); err != nil {
			return nil, err
		}
	}
	for i, c := range p.bb {
		enc, ok := c.(BytesEncoder)
		if !ok {
			return nil, fmt.Errorf("%w: encoding with codec %q", ErrUnsupported, p.names[len(p.aa)+1+i])
		}
		if out, err = enc.Encode(out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// decodeLimits appends to limits, for each bytes-to-bytes codec, the most
// bytes its Decode may return for a chunk that the array-to-bytes codec
// reads as last and that takes the given number of stored bytes. A negative
// value means no limit is known.
//
// The first codec decodes to exactly what the array-to-bytes codec wrote. A
// codec after one that gives its EncodedSize (a checksum, shuffle or array
// filter) decodes to that size, and one after a compressor of this package
// to that compressor's output, which no encoder makes much larger than its
// input: twice the size and 64 KiB allows for base64 and for any
// container's framing. Further compressors get 64 KiB each but do not
// double the size again, or a long list of them would lift the limit. How
// much a registered codec writes is not known, so the codecs after it have
// no limit.
//
// A shard has no exact size: it can hold unused space, such as the old bytes
// of inner chunks that zarrs 0.21 replaced by appending new ones. It may be
// twice as large as its index and inner chunks or, if that is more, take
// 64 KiB and ten times what is stored: still in proportion to what was
// fetched.
func (p *pipeline) decodeLimits(limits []int, last ChunkSpec, stored int) ([]int, error) {
	n, err := p.maxSerialized(last)
	if err != nil {
		return nil, err
	}
	doubled := false
	if n >= 0 && p.shard() != nil {
		n, doubled = max(2*n, 64<<10+10*stored), true
	}
	for _, c := range p.bb {
		limits = append(limits, n)
		if _, ok := c.(bytesFuncs); ok && !doubled {
			n, doubled = 2*n, true
		}
		n = maxEncoded(c, n, 64<<10)
	}
	return limits, nil
}

// maxSerialized returns the most bytes the array-to-bytes codec writes for a
// chunk described by in, or a negative value if that is not known. For vlen
// data that is the caller's limit, if there is one.
func (p *pipeline) maxSerialized(in ChunkSpec) (int, error) {
	switch ab := p.ab.(type) {
	case *bytesCodec:
		n, _ := ab.encodedSize(in)
		return n, nil
	case vlenCodec:
		if ab.maxBytes > 0 {
			return ab.maxBytes, nil
		}
	case *shardingCodec:
		return ab.fullSize(in)
	}
	return -1, nil
}

// maxEncoded returns the most bytes c encodes n bytes to if a compressor
// adds at most slack, or a negative value if that is not known or n is
// negative.
func maxEncoded(c BytesCodec, n, slack int) int {
	if n < 0 {
		return -1
	}
	if s, ok := c.(EncodedSizer); ok {
		return s.EncodedSize(n)
	}
	if _, ok := c.(bytesFuncs); ok {
		return n + slack
	}
	return -1
}

// ErrChunkTooLarge means that a chunk decompresses to more bytes than its
// array can hold, or that a vlen chunk exceeds Options.MaxVlenChunkBytes.
var ErrChunkTooLarge = errors.New("zarr: chunk too large")

// decodeAtMost decodes in with c, which may return at most max bytes if max
// is not negative. Codecs that cannot stop early decode all of in.
func decodeAtMost(c BytesCodec, in []byte, max int) ([]byte, error) {
	if f, ok := c.(bytesFuncs); ok && max >= 0 && f.decMax != nil {
		return f.decMax(in, max)
	}
	return c.Decode(in)
}

// encodedSize returns the encoded size of chunks described by in, if it
// depends only on their shape.
func (p *pipeline) encodedSize(in ChunkSpec) (int, bool) {
	specs, err := p.resolve(in)
	if err != nil {
		return 0, false
	}
	last := specs[len(specs)-1]
	sz, ok := p.ab.(interface {
		encodedSize(ChunkSpec) (int, bool)
	})
	if !ok {
		return 0, false
	}
	n, ok := sz.encodedSize(last)
	if !ok {
		return 0, false
	}
	for _, c := range p.bb {
		s, ok := c.(EncodedSizer)
		if !ok {
			return 0, false
		}
		n = s.EncodedSize(n)
	}
	return n, true
}

// checkEncoders encodes an empty input with each bytes-to-bytes codec that
// can encode, here and in the pipelines of sharding codecs, to surface
// options checked only when encoding. Codecs that only decode are left
// for writes to refuse.
func (p *pipeline) checkEncoders() error {
	for _, c := range p.bb {
		if e, ok := c.(BytesEncoder); ok {
			if _, err := e.Encode(nil); err != nil {
				return fmt.Errorf("codecs %s: %w", p, err)
			}
		}
	}
	if sc, ok := p.ab.(*shardingCodec); ok {
		if err := sc.innerPipe.checkEncoders(); err != nil {
			return err
		}
		return sc.indexPipe.checkEncoders()
	}
	return nil
}

// shard returns the pipeline's sharding codec, if it has one, whatever
// codecs come before or after it.
func (p *pipeline) shard() *shardingCodec {
	sc, _ := p.ab.(*shardingCodec)
	return sc
}

// sharding returns the sharding codec if it is the pipeline's only codec,
// in which case shards can be read and written partially, and the array's
// chunks are the inner chunks (as zarr-python reports them).
func (p *pipeline) sharding() *shardingCodec {
	if len(p.aa) == 0 && len(p.bb) == 0 {
		return p.shard()
	}
	return nil
}

// uncompressed returns the bytes codec if it is the pipeline's only codec, in
// which case each element is at a known place in the stored chunk.
func (p *pipeline) uncompressed() *bytesCodec {
	if len(p.aa) == 0 && len(p.bb) == 0 {
		b, _ := p.ab.(*bytesCodec)
		return b
	}
	return nil
}

func (p *pipeline) String() string { return strings.Join(p.names, ", ") }

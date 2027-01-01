package zarr

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"
)

// Array-to-array codecs: numcodecs filters (delta, fixedscaleoffset,
// quantize, astype, packbits, bitround, categorize) and the Zarr v3
// scale_offset and cast_value codecs. Arithmetic follows NumPy 2: Python
// numbers in configurations are "weak" (an operation on a float32 array
// takes them as float32 and stays float32), float16 operations compute in
// float32 and round, and integer arithmetic wraps.

// parseNumpyDType parses a NumPy dtype as numcodecs configurations write
// it: "<i4", "i4", "|u1", "float64", "bool", "<U5", "|O".
func parseNumpyDType(s string) (DataType, bool, error) {
	if dt, err := ParseDataType(s); err == nil {
		return dt, false, nil
	}
	raw, _ := json.Marshal(s)
	return parseV2DataType(raw, "vlen-utf8")
}

// numeric is an element of a real numeric or bool array: a float64
// (floats) or int64/uint64 bits (integers).
type numeric struct {
	isFloat  bool
	unsigned bool
	f        float64
	i        int64
	u        uint64
}

func readNumeric(dt DataType, b []byte) numeric {
	switch dt.Kind {
	case KindFloat:
		return numeric{isFloat: true, f: floatAt(dt, b)}
	case KindUint:
		return numeric{unsigned: true, u: uintAt(b, dt.Size, dt.Bits)}
	case KindBool:
		return numeric{unsigned: true, u: uint64(b[0] & 1)}
	}
	return numeric{i: intAt(b, dt.Size, dt.Bits)}
}

func (n numeric) float() float64 {
	switch {
	case n.isFloat:
		return n.f
	case n.unsigned:
		return float64(n.u)
	}
	return float64(n.i)
}

func (n numeric) bits() uint64 {
	if n.unsigned {
		return n.u
	}
	return uint64(n.i)
}

// writeNumeric stores n as dt with NumPy's astype rules: integers wrap,
// floats truncate towards zero when converted to integers, and narrow
// floats round to nearest even.
func writeNumeric(dt DataType, b []byte, n numeric) {
	switch dt.Kind {
	case KindFloat:
		putFloat(b, dt, roundTo(dt, n.float()))
	case KindBool:
		if n.float() != 0 {
			b[0] = 1
		} else {
			b[0] = 0
		}
	default:
		var v uint64
		if n.isFloat {
			f := math.Trunc(n.f)
			if f >= math.MaxInt64 {
				v = uint64(f)
			} else {
				v = uint64(int64(f))
			}
		} else {
			v = n.bits()
		}
		if dt.Bits != 0 {
			v &= 1<<dt.Bits - 1
		}
		putUint(b[:dt.Size], v)
	}
}

// weak returns the Python number f as NumPy takes it in an operation with an
// array of type dt: rounded to that type if it is a float type.
func weak(dt DataType, f float64) float64 {
	if dt.Kind == KindFloat {
		return roundTo(dt, f)
	}
	return f
}

// roundTo rounds f to the precision of float type dt.
func roundTo(dt DataType, f float64) float64 {
	if ff := dt.floatFormat(); ff != nil {
		return ff.decode(ff.encode(f))
	}
	if dt.Size == 4 {
		return float64(float32(f))
	}
	return f
}

// rounder returns the function that rounds the result of an operation on
// elements of float type dt, given in float64: float16 and narrower compute
// in float32 and round, as NumPy does. It returns nil for float64.
func rounder(dt DataType) func(float64) float64 {
	ff := dt.floatFormat()
	switch {
	case ff != nil:
		return func(f float64) float64 { return ff.decode(ff.encode(float64(float32(f)))) }
	case dt.Size == 4:
		return func(f float64) float64 { return float64(float32(f)) }
	}
	return nil
}

// eachFloat replaces every element of x by op of it, rounded to float type
// dt. The common types do not call a function to round.
func eachFloat(dt DataType, x []float64, op func(float64) float64) {
	switch round := rounder(dt); {
	case round == nil:
		for i, v := range x {
			x[i] = op(v)
		}
	case dt.Size == 4:
		for i, v := range x {
			x[i] = float64(float32(op(v)))
		}
	default:
		for i, v := range x {
			x[i] = round(op(v))
		}
	}
}

func elementCount(a *NDArray) int { return int(numElements(a.Shape)) }

// filterBlock is how many elements the filters load, compute and store at a
// time, so that the type of the elements is looked at once a block.
const filterBlock = 512

// mapFloats converts a to type to, computing on blocks of its elements of type
// from as float64 numbers.
func mapFloats(a *NDArray, from, to DataType, f func(x []float64)) *NDArray {
	return mapBlocks(a, from, to, loadReals, f, storeReals)
}

// mapInts is mapFloats for integer types, with 64 bits that wrap.
func mapInts(a *NDArray, from, to DataType, f func(x []uint64)) *NDArray {
	return mapBlocks(a, from, to, loadNumbers[uint64], f, storeInts)
}

func mapBlocks[T float64 | uint64](a *NDArray, from, to DataType, load func([]T, DataType, []byte), f func([]T), store func([]byte, DataType, []T)) *NDArray {
	n := elementCount(a)
	out := &NDArray{Shape: a.Shape, DataType: to, Data: make([]byte, n*to.Size)}
	var buf [filterBlock]T
	for i := 0; i < n; i += filterBlock {
		x := buf[:min(filterBlock, n-i)]
		load(x, from, a.Data[i*from.Size:])
		f(x)
		store(out.Data[i*to.Size:], to, x)
	}
	return out
}

// loadReals sets x to elements of b as numeric.float gives them.
func loadReals(x []float64, dt DataType, b []byte) {
	if dt.Kind != KindBool {
		loadNumbers(x, dt, b)
		return
	}
	for i := range x {
		x[i] = float64(b[i] & 1)
	}
}

// storeReals writes x as writeNumeric does.
func storeReals(b []byte, dt DataType, x []float64) {
	switch {
	case dt.Kind == KindFloat:
		storeFloats(b, dt, x)
	case isInt(dt):
		var ints [filterBlock]uint64
		for i, v := range x {
			if v >= math.MaxInt64 {
				ints[i] = uint64(v)
			} else {
				ints[i] = uint64(int64(v)) // truncates
			}
		}
		storeInts(b, dt, ints[:len(x)])
	default:
		for i, v := range x {
			writeNumeric(dt, b[i*dt.Size:], numeric{isFloat: true, f: v})
		}
	}
}

// storeInts writes the low bits of x as an integer type.
func storeInts(b []byte, dt DataType, x []uint64) {
	switch dt.Size {
	case 1:
		mask := byte(1<<intBitsOf(dt) - 1)
		for i, v := range x {
			b[i] = byte(v) & mask
		}
	case 2:
		for i, v := range x {
			binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
		}
	case 4:
		for i, v := range x {
			binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
		}
	default:
		for i, v := range x {
			binary.LittleEndian.PutUint64(b[8*i:], v)
		}
	}
}

// isInt reports whether dt is an integer type, also one of less than a byte.
func isInt(dt DataType) bool {
	switch dt.Kind {
	case KindInt, KindUint, KindDatetime, KindTimedelta:
		return true
	}
	return false
}

// mapArray converts every element of a (type from) into a new array of
// type to and shape.
func mapArray(a *NDArray, from, to DataType, shape []uint64, f func(numeric) numeric) *NDArray {
	n := elementCount(a)
	out := &NDArray{Shape: shape, DataType: to, Data: make([]byte, n*to.Size)}
	for i := range n {
		writeNumeric(to, out.Data[i*to.Size:], f(readNumeric(from, a.Data[i*from.Size:])))
	}
	return out
}

// castArray converts a to type to with NumPy's astype rules. They cover the
// bits of NaNs, which are data to a filter that takes numbers in the other
// byte order: 287.25 as a float16 is a NaN with its bytes reversed.
func castArray(a *NDArray, from, to DataType) *NDArray {
	if from.Equal(to) {
		return &NDArray{Shape: a.Shape, DataType: to, Data: slices.Clone(a.Data)}
	}
	var out *NDArray
	switch {
	case from.Kind == KindFloat && (to.Kind == KindFloat || isInt(to)):
		out = mapFloats(a, from, to, func([]float64) {})
	case isInt(from) && isInt(to):
		out = mapInts(a, from, to, func([]uint64) {})
	default:
		out = mapArray(a, from, to, a.Shape, func(v numeric) numeric { return v })
	}
	// NumPy converts a float16 NaN itself, keeping the sign and the leading
	// bits of the payload. Between float32 and float64 the processor does.
	mantissa := map[string]int{"float16": 10, "float32": 23, "float64": 52}
	m, n := mantissa[from.Name], mantissa[to.Name]
	if m == 0 || n == 0 || min(m, n) > 10 {
		return out
	}
	sign, outSign := uint64(1)<<(8*from.Size-1), uint64(1)<<(8*to.Size-1)
	inf, outInf := sign-1<<m, outSign-1<<n
	for i := range elementCount(a) {
		b := getUint(a.Data[i*from.Size:], from.Size)
		if b&^sign <= inf {
			continue
		}
		nan := outInf | max((b&^sign-inf)<<(52-m)>>(52-n), 1)
		if b&sign != 0 {
			nan |= outSign
		}
		putUint(out.Data[i*to.Size:(i+1)*to.Size], nan)
	}
	return out
}

// ---------------------------------------------------------------------------
// numcodecs filters

// numcodecsFilter is a shape-preserving filter with an optional change of
// data type (astype).
type numcodecsFilter struct {
	dtype, astype       DataType
	dtypeBig, astypeBig bool
	// swap is set if dtype has the other byte order than the data, which
	// only Zarr v2 data has. numcodecs takes a chunk's bytes as dtype, so
	// it computes on the elements with their bytes reversed.
	swap           bool
	encode, decode func(a *NDArray, in, out DataType) *NDArray
	// check, if set, returns an error for chunks that encode must not store.
	// Resolve does not ask it about the fill value: an array whose fill value
	// is refused in a chunk can still be created and read, as in zarr-python.
	check        func(a *NDArray, in, out DataType) error
	requireFloat bool
}

// realNumbers reports whether elements of dt are single real numbers, which
// readNumeric and writeNumeric handle: not complex numbers, strings, raw
// bytes or structs.
func realNumbers(dt DataType) bool {
	switch dt.Kind {
	case KindBool, KindInt, KindUint, KindFloat, KindDatetime, KindTimedelta:
		return true
	}
	return false
}

// integerView reports whether the elements of in, of any fixed-size type,
// are numbers to the filter: numcodecs takes a chunk's bytes as the filter's
// dtype, and any bytes are integers of their size. Elements are held here
// with each number in them swapped to little-endian, so the integers are the
// ones numcodecs computes on only if the byte orders agree and swapping an
// element's numbers, if it has to be done, reverses the whole element.
func (f *numcodecsFilter) integerView(in ChunkSpec) bool {
	switch f.dtype.Kind {
	case KindInt, KindUint, KindDatetime, KindTimedelta:
	default:
		return false
	}
	size := in.DataType.Size
	if f.dtype.Size != size || f.dtype.Bits != 0 {
		return false
	}
	units := in.DataType.swapUnits()
	switch {
	case size == 1:
		return true
	case len(units) == 1 && units[0][1] == size:
		return f.dtypeBig == in.bigEndian
	}
	return !f.dtypeBig && (len(units) == 0 || !in.bigEndian)
}

func (f *numcodecsFilter) Resolve(in ChunkSpec) (ChunkSpec, error) {
	if f.requireFloat && in.DataType.Kind != KindFloat {
		return in, fmt.Errorf("needs floating-point data, not %s", in.DataType.Name)
	}
	// The filters read each element as one real number. Of anything else
	// they would read the first eight bytes, or panic on a wider element.
	from := in.DataType
	if f.integerView(in) {
		from = f.dtype
	}
	for _, dt := range []DataType{from, f.astype} {
		if !realNumbers(dt) {
			return in, fmt.Errorf("does not support %s data", dt.Name)
		}
	}
	out := in
	out.DataType = f.astype
	// The fill value through the filter.
	if in.FillValue != nil {
		out.FillValue = f.encode(in.FillValue, in.DataType, f.astype)
		out.FillValue.Shape = []uint64{}
	}
	return keepFill(in, out), nil
}

// keepFill returns out, what a numcodecs filter makes of chunks described by
// in, with the fill value of in converted to out's data type. The filter is
// not applied to it: zarr-python leaves the fill value alone, so a missing
// inner chunk of a shard behind these filters holds the array's fill value.
// (scale_offset and cast_value do transform it, as they are specified to.)
// With filterFill, out keeps its own fill value, the filtered one.
func keepFill(in, out ChunkSpec) ChunkSpec {
	if in.FillValue != nil && !in.filterFill {
		out.fillFrom = cmp.Or(in.fillFrom, in.FillValue)
		out.FillValue = castArray(out.fillFrom, out.fillFrom.DataType, out.DataType)
	}
	return out
}

func (f *numcodecsFilter) outputBigEndian() bool { return f.astypeBig }

// wholeInts reports whether elements of dt are integers that fill their
// bytes (datetimes and timedeltas are int64 counts): any bytes of that size
// are one of its values, and reading and writing it changes no bit.
func wholeInts(dt DataType) bool {
	switch dt.Kind {
	case KindInt, KindUint, KindDatetime, KindTimedelta:
		return dt.Bits == 0
	}
	return false
}

// source returns the data type the filter computes on for chunks of type
// dt. numcodecs takes a chunk's bytes as the configured dtype, whatever the
// array's: delta with dtype "<i4" on float32 data differences the bit
// patterns, and decoding returns them unchanged. An integer dtype of
// another kind than dt is therefore the type computed on. For numbers,
// parseFilter refuses the other dtypes of another kind.
func (f *numcodecsFilter) source(dt DataType) DataType {
	if f.dtype.Kind != dt.Kind && f.dtype.Size == dt.Size && wholeInts(f.dtype) {
		return f.dtype
	}
	return dt
}

func (f *numcodecsFilter) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	if f.swap {
		a = &NDArray{Shape: a.Shape, DataType: a.DataType, Data: byteSwap(f.dtype, a.Data)}
	}
	from := f.source(in.DataType)
	if f.check != nil {
		if err := f.check(a, from, f.astype); err != nil {
			return nil, err
		}
	}
	out := f.encode(a, from, f.astype)
	out.Shape = in.Shape
	return out, nil
}

func (f *numcodecsFilter) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	out := f.decode(a, f.astype, f.source(in.DataType))
	if f.swap {
		swapInPlace(f.dtype, out.Data)
	}
	// The bytes computed as source are the chunk's.
	out.Shape, out.DataType = in.Shape, in.DataType
	return out, nil
}

// parseFilter reads dtype and astype ("astype" defaults to dtype; dtype
// defaults to the chunk's data type).
func parseFilter(in ChunkSpec, dtypeStr, astypeStr string) (*numcodecsFilter, error) {
	f := &numcodecsFilter{dtype: in.DataType, astype: in.DataType, astypeBig: in.bigEndian}
	if dtypeStr != "" {
		dt, big, err := parseNumpyDType(dtypeStr)
		if err != nil {
			return nil, err
		}
		f.dtypeBig = big
		if in.DataType.Kind != 0 && dt.Size != in.DataType.Size {
			return nil, fmt.Errorf("dtype %s does not match the %s data", dtypeStr, in.DataType.Name)
		}
		// Numbers taken as a dtype of another kind (see source) keep their
		// bits only as integers: reading a float32 quiets a signaling NaN,
		// a bool is one bit, and other types are not one number. numcodecs
		// loses data through float and bool dtypes too.
		switch in.DataType.Kind {
		case KindBool, KindInt, KindUint, KindFloat, KindDatetime, KindTimedelta:
			if dt.Kind != in.DataType.Kind && !wholeInts(dt) {
				return nil, fmt.Errorf("dtype %s does not match the %s data", dtypeStr, in.DataType.Name)
			}
		}
		f.dtype, f.astype = dt, dt
		f.astypeBig, f.swap = big, in.v2 && big != in.bigEndian
	}
	if astypeStr != "" {
		dt, big, err := parseNumpyDType(astypeStr)
		if err != nil {
			return nil, err
		}
		f.astype, f.astypeBig = dt, big
	}
	return f, nil
}

// sumType returns the type in which delta adds up differences of type a to
// decode them as type b: the one np.cumsum(enc, out=dec) takes, to which
// NumPy promotes the two. With a float on either side it is the smallest
// float that holds both, where an integer of n bytes takes 2n, up to 8.
// Integers add up as integers, which loses nothing. (NumPy adds uint64 and
// signed integers in float64, which loses the last digits of large numbers.)
func sumType(a, b DataType) DataType {
	if a.Kind != KindFloat {
		a, b = b, a
	}
	switch n := min(2*b.Size, 8); {
	case a.Kind != KindFloat:
		return a
	case b.Kind == KindFloat && b.Size > a.Size:
		return b
	case b.Kind != KindFloat && n > a.Size:
		return MustDataType(fmt.Sprintf("float%d", 8*n))
	}
	return a
}

// checkFirst refuses a chunk for delta if to, the astype, is a signed integer
// type that does not hold the first number. The others are added to that one,
// so they would usually be wrong, too. numcodecs also refuses it: for signed
// integers NumPy checks the assignment enc[0] = arr[0], but not the array of
// differences that follows. Of the other types it checks neither.
//
// numcodecs also refuses unsigned numbers that wrap around and back. As an
// int16, 40000 is -25536, which reads as the uint16 40000, here and in
// numcodecs. Nothing is lost, so zarr-go writes them.
func checkFirst(a *NDArray, from, to DataType) error {
	if to.Kind != KindInt || elementCount(a) == 0 {
		return nil
	}
	first := readNumeric(from, a.Data)
	buf := make([]byte, to.Size)
	fits := func(n numeric) bool { return castOne(buf, n, to, roundTowardsZero, "") == nil }
	if fits(first) || first.unsigned && fits(numeric{i: intAt(a.Data, from.Size, from.Bits)}) {
		return nil
	}
	var v any = first.i
	switch {
	case first.isFloat:
		v = first.f
	case first.unsigned:
		v = first.u
	}
	return fmt.Errorf("zarr: delta: first number %v does not fit astype %s", v, to.Name)
}

func init() {
	RegisterCodec("numcodecs.delta", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct{ DType, AsType string }
		if err := parseConfig(cfg, &struct {
			DType  *string `json:"dtype"`
			AsType *string `json:"astype"`
		}{&c.DType, &c.AsType}); err != nil {
			return nil, err
		}
		f, err := parseFilter(in, c.DType, c.AsType)
		if err != nil {
			return nil, err
		}
		f.check = checkFirst
		f.encode = func(a *NDArray, from, to DataType) *NDArray {
			first := true
			switch {
			case from.Kind == KindFloat:
				prev := 0.0
				return mapFloats(a, from, to, func(x []float64) {
					was := x[0]
					eachFloat(from, x, func(v float64) float64 {
						d := v - prev
						prev = v
						return d
					})
					if first {
						x[0], first = roundTo(from, was), false
					}
				})
			case isInt(from) && isInt(to) && intBitsOf(to) <= intBitsOf(from):
				// Cutting the difference off to dtype first changes nothing.
				var prev uint64
				return mapInts(a, from, to, func(x []uint64) {
					for i, v := range x {
						x[i], prev = v-prev, v
					}
				})
			}
			prev := numeric{}
			tmp := make([]byte, from.Size)
			return mapArray(a, from, to, a.Shape, func(cur numeric) numeric {
				d := cur
				if !first {
					d = numeric{unsigned: cur.unsigned, i: cur.i - prev.i, u: cur.u - prev.u}
				}
				first, prev = false, cur
				// The difference lives in dtype (wrapping), then is cast.
				writeNumeric(from, tmp, d)
				return readNumeric(from, tmp)
			})
		}
		f.decode = func(a *NDArray, from, to DataType) *NDArray {
			// np.cumsum(enc, out=dec): accumulate in sumType, store as dtype.
			sum := sumType(from, to)
			if sum.Kind != KindFloat {
				var acc uint64
				if isInt(from) && isInt(to) {
					return mapInts(a, from, to, func(x []uint64) {
						for i, v := range x {
							acc += v
							x[i] = acc
						}
					})
				}
				return mapArray(a, from, to, a.Shape, func(v numeric) numeric {
					acc += v.bits()
					return numeric{i: int64(acc), u: acc, unsigned: to.Kind == KindUint}
				})
			}
			round, first, acc := rounder(sum), true, 0.0
			return mapFloats(a, from, to, func(x []float64) {
				for i, v := range x {
					switch {
					case first:
						acc, first = v, false
					case acc != acc:
						// The first NaN stays as in NumPy, whose sum makes it a
						// quiet one. A sum of two NaNs here could be either of them,
						// as the compiler orders them.
						acc = math.Float64frombits(math.Float64bits(acc) | 1<<51)
					case round == nil:
						acc += v
					default:
						acc = round(acc + v)
					}
					x[i] = acc
				}
			})
		}
		return f, nil
	})

	RegisterCodec("numcodecs.fixedscaleoffset", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Offset json.Number `json:"offset"`
			Scale  json.Number `json:"scale"`
			DType  string      `json:"dtype"`
			AsType string      `json:"astype"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		f, err := parseFilter(in, c.DType, c.AsType)
		if err != nil {
			return nil, err
		}
		c.Offset, c.Scale = cmp.Or(c.Offset, "0"), cmp.Or(c.Scale, "1")
		offInt, offIsInt := pyInt(c.Offset)
		scaleInt, scaleIsInt := pyInt(c.Scale)
		off, scale := pyFloat(c.Offset), pyFloat(c.Scale)
		f.encode = func(a *NDArray, from, to DataType) *NDArray {
			off, scale := weak(from, off), weak(from, scale)
			ints := from
			if from.Kind == KindBool {
				ints = MustDataType("int64") // what NumPy makes of a bool and an int
			}
			if from.Kind == KindFloat {
				return mapFloats(a, from, to, func(x []float64) {
					eachFloat(from, x, func(v float64) float64 { return v - off })
					eachFloat(from, x, func(v float64) float64 { return v * scale })
					eachFloat(from, x, math.RoundToEven)
				})
			}
			tmp := make([]byte, ints.Size)
			return mapArray(a, from, to, a.Shape, func(v numeric) numeric {
				switch {
				case offIsInt && scaleIsInt:
					// Integer arithmetic in dtype, wrapping.
					writeNumeric(ints, tmp, numeric{i: (v.i - offInt) * scaleInt, u: (v.u - uint64(offInt)) * uint64(scaleInt), unsigned: v.unsigned})
					return readNumeric(ints, tmp)
				case offIsInt:
					writeNumeric(ints, tmp, numeric{i: v.i - offInt, u: v.u - uint64(offInt), unsigned: v.unsigned})
					return numeric{isFloat: true, f: math.RoundToEven(readNumeric(ints, tmp).float() * scale)}
				}
				return numeric{isFloat: true, f: math.RoundToEven((v.float() - off) * scale)}
			})
		}
		f.decode = func(a *NDArray, from, to DataType) *NDArray {
			off, scale := weak(from, off), weak(from, scale)
			return mapFloats(a, from, to, func(x []float64) {
				if from.Kind == KindFloat {
					eachFloat(from, x, func(v float64) float64 { return v / scale })
					eachFloat(from, x, func(v float64) float64 { return v + off })
					return
				}
				for i, v := range x {
					x[i] = v/scale + off
				}
			})
		}
		return f, nil
	})

	RegisterCodec("numcodecs.quantize", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Digits int    `json:"digits"`
			DType  string `json:"dtype"`
			AsType string `json:"astype"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		f, err := parseFilter(in, c.DType, c.AsType)
		if err != nil {
			return nil, err
		}
		if f.dtype.Kind != KindFloat || f.astype.Kind != KindFloat {
			return nil, fmt.Errorf("quantize supports only floating point data")
		}
		f.requireFloat = true
		precision := math.Pow(10, -float64(c.Digits))
		exp := math.Log10(precision)
		if exp < 0 {
			exp = math.Floor(exp)
		} else {
			exp = math.Ceil(exp)
		}
		bits := math.Ceil(math.Log2(math.Pow(10, -exp)))
		scale := math.Pow(2, bits)
		// numcodecs rounds the scale to dtype as well. It is a power of two,
		// so that matters only where it is too large for the type, as for 5
		// digits in a float16. numcodecs then makes every number NaN. The
		// scale is not rounded here, which keeps the numbers near zero.
		f.encode = func(a *NDArray, from, to DataType) *NDArray {
			return mapFloats(a, from, to, func(x []float64) {
				eachFloat(from, x, func(v float64) float64 { return scale * v })
				eachFloat(from, x, math.RoundToEven)
				eachFloat(from, x, func(v float64) float64 { return v / scale })
			})
		}
		f.decode = castArray
		return f, nil
	})

	RegisterCodec("numcodecs.astype", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Encode string `json:"encode_dtype"`
			Decode string `json:"decode_dtype"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		if c.Encode == "" {
			return nil, fmt.Errorf("astype needs encode_dtype")
		}
		f, err := parseFilter(in, c.Decode, c.Encode)
		if err != nil {
			return nil, err
		}
		f.encode, f.decode = castArray, castArray
		return f, nil
	})

	RegisterCodec("numcodecs.bitround", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Keepbits int `json:"keepbits"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		if c.Keepbits < 0 {
			return nil, fmt.Errorf("keepbits must be zero or positive")
		}
		return bitRound{keepbits: c.Keepbits}, nil
	})

	RegisterCodec("numcodecs.packbits", func(json.RawMessage, ChunkSpec) (any, error) { return packBits{}, nil })

	RegisterCodec("numcodecs.categorize", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Labels []string `json:"labels"`
			DType  string   `json:"dtype"`
			AsType string   `json:"astype"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		at, big, err := parseNumpyDType(cmp.Or(c.AsType, "|u1"))
		if err != nil {
			return nil, err
		}
		if at.Kind != KindInt && at.Kind != KindUint {
			return nil, fmt.Errorf("categorize astype must be an integer type")
		}
		return &categorize{labels: c.Labels, astype: at, big: big}, nil
	})

	RegisterCodec("scale_offset", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		var c struct {
			Offset json.RawMessage `json:"offset"`
			Scale  json.RawMessage `json:"scale"`
		}
		if err := parseConfig(cfg, &c); err != nil {
			return nil, err
		}
		return newScaleOffset(c.Offset, c.Scale, in.DataType)
	})

	RegisterCodec("cast_value", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		return newCastValue(cfg, in.DataType)
	})
}

// pyFloat parses a JSON number as Python's json does. NaN, which Python
// writes bare, is Python's: without the payload of math.NaN, which
// strconv.ParseFloat returns.
func pyFloat(n json.Number) float64 {
	f, _ := strconv.ParseFloat(string(n), 64)
	if math.IsNaN(f) {
		return math.Float64frombits(0x7ff8000000000000)
	}
	return f
}

// pyInt reports whether a JSON number is an integer literal (a Python int).
func pyInt(n json.Number) (int64, bool) {
	if strings.ContainsAny(string(n), ".eE") {
		return 0, false
	}
	v, err := n.Int64()
	return v, err == nil
}

// ---------------------------------------------------------------------------
// bitround

// bitRound is numcodecs.bitround: lossy rounding of float mantissas to
// keepbits bits (decoding is the identity).
type bitRound struct{ keepbits int }

func (b bitRound) Resolve(in ChunkSpec) (ChunkSpec, error) {
	if in.DataType.Kind != KindFloat || in.DataType.floatFormat() != nil && in.DataType.Name != "float16" {
		return in, fmt.Errorf("bitround needs float16/32/64 data, not %s", in.DataType.Name)
	}
	return in, nil
}

func (b bitRound) Decode(_ context.Context, a *NDArray, _ ChunkSpec) (*NDArray, error) { return a, nil }

func (b bitRound) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	size := in.DataType.Size
	bits := map[int]int{2: 10, 4: 23, 8: 52}[size]
	if b.keepbits > bits {
		return nil, fmt.Errorf("zarr: bitround keepbits %d too large for %s", b.keepbits, in.DataType.Name)
	}
	if b.keepbits == bits {
		return a, nil
	}
	maskbits := uint(bits - b.keepbits)
	mask := ^uint64(0) << maskbits
	half := uint64(1)<<(maskbits-1) - 1
	out := &NDArray{Shape: a.Shape, DataType: a.DataType, Data: make([]byte, len(a.Data))}
	for i := 0; i+size <= len(a.Data); i += size {
		v := getUint(a.Data[i:i+size], size)
		v += (v>>maskbits)&1 + half
		putUint(out.Data[i:i+size], v&mask)
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// packbits

// packBits is numcodecs.packbits: bools packed 8 per byte (most
// significant bit first) after a byte counting the padding bits.
type packBits struct{}

func (packBits) Resolve(in ChunkSpec) (ChunkSpec, error) {
	if in.DataType.Kind != KindBool {
		return in, fmt.Errorf("packbits needs bool data, not %s", in.DataType.Name)
	}
	out := in
	out.Shape, out.DataType = []uint64{1 + (numElements(in.Shape)+7)/8}, MustDataType("uint8")
	out.FillValue = fillValue{fixed: []byte{0}}.ndarray(out.DataType)
	return keepFill(in, out), nil
}

func (packBits) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	n := len(a.Data)
	out := make([]byte, 1+(n+7)/8)
	if n%8 != 0 {
		out[0] = byte(8 - n%8)
	}
	for i, b := range a.Data {
		if b != 0 {
			out[1+i/8] |= 0x80 >> (i % 8)
		}
	}
	return &NDArray{Shape: []uint64{uint64(len(out))}, DataType: MustDataType("uint8"), Data: out}, nil
}

func (packBits) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	if len(a.Data) < 1 {
		return nil, fmt.Errorf("zarr: empty packbits buffer")
	}
	n := 8*(len(a.Data)-1) - int(a.Data[0])
	if want := int(numElements(in.Shape)); n != want || int(a.Data[0]) > 7 {
		return nil, fmt.Errorf("zarr: packbits buffer holds %d bits, expected %d", n, want)
	}
	out := make([]byte, n)
	for i := range out {
		if a.Data[1+i/8]&(0x80>>(i%8)) != 0 {
			out[i] = 1
		}
	}
	return &NDArray{Shape: in.Shape, DataType: in.DataType, Data: out}, nil
}

// ---------------------------------------------------------------------------
// categorize (Zarr v2 only)

type categorize struct {
	labels []string
	astype DataType
	big    bool
}

func (c *categorize) outputBigEndian() bool { return c.big }

func (c *categorize) Resolve(in ChunkSpec) (ChunkSpec, error) {
	if in.DataType.Kind != KindString && in.DataType.Kind != KindFixedString {
		return in, fmt.Errorf("categorize needs string data, not %s", in.DataType.Name)
	}
	out := in
	out.DataType = c.astype
	out.FillValue = fillValue{fixed: make([]byte, c.astype.Size)}.ndarray(c.astype)
	return out, nil
}

func (c *categorize) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	vals, err := a.Values()
	if err != nil {
		return nil, err
	}
	strs := vals.([]string)
	out := &NDArray{Shape: in.Shape, DataType: c.astype, Data: make([]byte, len(strs)*c.astype.Size)}
	for i, s := range strs {
		for k, l := range c.labels {
			if s == l {
				putUint(out.Data[i*c.astype.Size:(i+1)*c.astype.Size], uint64(k+1))
			}
		}
	}
	return out, nil
}

func (c *categorize) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	n := elementCount(a)
	strs := make([]string, n)
	for i := range strs {
		k := uintAt(a.Data[i*c.astype.Size:], c.astype.Size, 0)
		if k >= 1 && k <= uint64(len(c.labels)) {
			strs[i] = c.labels[k-1]
		}
	}
	return FromValues(in.Shape, in.DataType, strs)
}

// ---------------------------------------------------------------------------
// scale_offset

// scaleOffset encodes (x - offset) * scale and decodes x / scale + offset
// in the array's own data type; integer overflow and inexact integer
// division are errors.
type scaleOffset struct{ offset, scale numeric }

func newScaleOffset(offRaw, scaleRaw json.RawMessage, dt DataType) (*scaleOffset, error) {
	if dt.Kind != KindInt && dt.Kind != KindUint && dt.Kind != KindFloat {
		return nil, fmt.Errorf("scale_offset supports only integer and floating-point data, not %s", dt.Name)
	}
	parse := func(raw json.RawMessage, dflt string) (numeric, error) {
		if len(raw) == 0 {
			raw = json.RawMessage(dflt)
		}
		// Strings that look like integers are accepted for integer types.
		var s string
		if json.Unmarshal(raw, &s) == nil && dt.Kind != KindFloat {
			if _, err := strconv.ParseInt(s, 10, 64); err == nil {
				raw = json.RawMessage(s)
			}
		}
		fv, err := parseFillValue(raw, dt)
		if err != nil {
			return numeric{}, fmt.Errorf("scale_offset value %s is not representable in %s", raw, dt.Name)
		}
		return readNumeric(dt, fv.fixed), nil
	}
	off, err := parse(offRaw, "0")
	if err != nil {
		return nil, err
	}
	sc, err := parse(scaleRaw, "1")
	if err != nil {
		return nil, err
	}
	if sc.float() == 0 {
		return nil, fmt.Errorf("scale_offset scale must be non-zero")
	}
	return &scaleOffset{offset: off, scale: sc}, nil
}

func (s *scaleOffset) Resolve(in ChunkSpec) (ChunkSpec, error) {
	out := in
	if in.FillValue != nil {
		f, err := s.Encode(context.Background(), &NDArray{Shape: []uint64{1}, DataType: in.DataType, Data: in.FillValue.Data}, in.withShape([]uint64{1}))
		if err != nil {
			return in, fmt.Errorf("scale_offset fill value: %w", err)
		}
		f.Shape = []uint64{}
		out.FillValue, out.fillFrom = f, nil
	}
	return out, nil
}

// intBounds returns the exact range of an integer type.
func intBounds(dt DataType) (lo int64, hi uint64) {
	bits := intBitsOf(dt)
	if dt.Kind == KindUint {
		return 0, math.MaxUint64 >> (64 - bits)
	}
	return -1 << (bits - 1), uint64(1)<<(bits-1) - 1
}

func (s *scaleOffset) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	return s.apply(a, in.DataType, true)
}

func (s *scaleOffset) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	return s.apply(a, in.DataType, false)
}

func (s *scaleOffset) apply(a *NDArray, dt DataType, encode bool) (*NDArray, error) {
	off, scale := s.offset.f, s.scale.f
	switch {
	case dt.Kind == KindFloat && encode:
		return mapFloats(a, dt, dt, func(x []float64) {
			eachFloat(dt, x, func(v float64) float64 { return v - off })
			eachFloat(dt, x, func(v float64) float64 { return v * scale })
		}), nil
	case dt.Kind == KindFloat:
		return mapFloats(a, dt, dt, func(x []float64) {
			eachFloat(dt, x, func(v float64) float64 { return v / scale })
			eachFloat(dt, x, func(v float64) float64 { return v + off })
		}), nil
	}
	op, bad, badAt := newIntOp(dt, s.offset, s.scale), false, numeric{}
	out := mapArray(a, dt, dt, a.Shape, func(v numeric) numeric {
		r, ok := numeric{}, false
		if encode {
			r, ok = op.encode(v)
		} else {
			r, ok = op.decode(v)
		}
		if !ok && !bad {
			bad, badAt = true, v
		}
		return r
	})
	switch {
	case !bad:
		return out, nil
	case encode:
		lo, hi := intBounds(dt)
		return nil, fmt.Errorf("zarr: scale_offset produced a value outside the range of %s [%d, %d]", dt.Name, lo, hi)
	}
	return nil, fmt.Errorf("zarr: scale_offset decode of %v is not exact or out of range for %s", badAt.float(), dt.Name)
}

// signed is an integer as sign and magnitude. The difference of two numbers
// of the same integer type always fits.
type signed struct {
	neg bool
	abs uint64
}

func (n numeric) signed() signed {
	if n.unsigned || n.i >= 0 {
		return signed{abs: n.bits()}
	}
	return signed{neg: true, abs: -uint64(n.i)}
}

// add returns a+b; ok is false if the magnitude overflows.
func (a signed) add(b signed) (signed, bool) {
	switch {
	case a.neg == b.neg:
		sum, carry := bits.Add64(a.abs, b.abs, 0)
		return signed{a.neg, sum}, carry == 0
	case a.abs >= b.abs:
		return signed{a.neg, a.abs - b.abs}, true
	}
	return signed{b.neg, b.abs - a.abs}, true
}

// intOp computes (v - off) * scale (encode) or v / scale + off (decode,
// requiring exact division) exactly, failing if the result is outside dt.
type intOp struct {
	off, minusOff, scale signed
	below, above         uint64 // the magnitudes of dt's bounds
	unsigned             bool
}

func newIntOp(dt DataType, off, scale numeric) *intOp {
	lo, hi := intBounds(dt)
	o := off.signed()
	return &intOp{off: o, minusOff: signed{!o.neg, o.abs}, scale: scale.signed(), below: -uint64(lo), above: hi, unsigned: dt.Kind == KindUint}
}

func (o *intOp) result(r signed, ok bool) (numeric, bool) {
	if !ok || r.neg && r.abs > o.below || !r.neg && r.abs > o.above {
		return numeric{}, false
	}
	v := r.abs
	if r.neg {
		v = -v
	}
	return numeric{unsigned: o.unsigned, i: int64(v), u: v}, true
}

func (o *intOp) encode(v numeric) (numeric, bool) {
	d, ok := v.signed().add(o.minusOff)
	hi, lo := bits.Mul64(d.abs, o.scale.abs)
	return o.result(signed{d.neg != o.scale.neg, lo}, ok && hi == 0)
}

func (o *intOp) decode(v numeric) (numeric, bool) {
	x := v.signed()
	q := x.abs / o.scale.abs
	r, ok := signed{x.neg != o.scale.neg, q}.add(o.off)
	return o.result(r, ok && q*o.scale.abs == x.abs)
}

// ---------------------------------------------------------------------------
// cast_value

type castValue struct {
	to         DataType
	rounding   roundingMode
	outOfRange string // "", "clamp", "wrap"
	encodeMap  [][2]json.RawMessage
	decodeMap  [][2]json.RawMessage
}

var castTypes = map[string]bool{
	"int2": true, "int4": true, "int8": true, "int16": true, "int32": true, "int64": true,
	"uint2": true, "uint4": true, "uint8": true, "uint16": true, "uint32": true, "uint64": true,
	"float4_e2m1fn": true, "float6_e2m3fn": true, "float6_e3m2fn": true, "float8_e3m4": true,
	"float8_e4m3": true, "float8_e4m3b11fnuz": true, "float8_e4m3fnuz": true, "float8_e5m2": true,
	"float8_e5m2fnuz": true, "float8_e8m0fnu": true, "bfloat16": true, "float16": true, "float32": true, "float64": true,
}

var castRounding = map[string]roundingMode{
	"": roundNearestEven, "nearest-even": roundNearestEven, "towards-zero": roundTowardsZero,
	"towards-positive": roundTowardsPositive, "towards-negative": roundTowardsNegative, "nearest-away": roundNearestAway,
}

func newCastValue(cfg json.RawMessage, from DataType) (*castValue, error) {
	var c struct {
		DataType   json.RawMessage `json:"data_type"`
		Rounding   string          `json:"rounding"`
		OutOfRange *string         `json:"out_of_range"`
		ScalarMap  struct {
			Encode [][2]json.RawMessage `json:"encode"`
			Decode [][2]json.RawMessage `json:"decode"`
		} `json:"scalar_map"`
	}
	if err := parseConfig(cfg, &c); err != nil {
		return nil, err
	}
	to, err := parseDataType(c.DataType)
	if err != nil {
		return nil, err
	}
	if !castTypes[to.Name] {
		return nil, fmt.Errorf("cast_value supports only integer and floating-point types, not %s", to.Name)
	}
	if from.Kind != 0 && !castTypes[from.Name] {
		return nil, fmt.Errorf("cast_value supports only integer and floating-point types, not %s", from.Name)
	}
	rounding, ok := castRounding[c.Rounding]
	if !ok {
		return nil, fmt.Errorf("invalid cast_value rounding %q", c.Rounding)
	}
	cv := &castValue{to: to, rounding: rounding, encodeMap: c.ScalarMap.Encode, decodeMap: c.ScalarMap.Decode}
	if c.OutOfRange != nil {
		cv.outOfRange = *c.OutOfRange
		switch cv.outOfRange {
		case "clamp":
		case "wrap":
			if to.Kind == KindFloat {
				return nil, fmt.Errorf("out_of_range \"wrap\" is only valid for integer target types")
			}
		default:
			return nil, fmt.Errorf("invalid cast_value out_of_range %q", cv.outOfRange)
		}
	}
	return cv, nil
}

func (c *castValue) Resolve(in ChunkSpec) (ChunkSpec, error) {
	out := in
	out.DataType = c.to
	if in.FillValue != nil {
		f, err := c.convert(&NDArray{Shape: []uint64{1}, DataType: in.DataType, Data: in.FillValue.Data}, in.DataType, c.to, c.encodeMap)
		if err != nil {
			return in, fmt.Errorf("cast_value fill value: %w", err)
		}
		f.Shape = []uint64{}
		out.FillValue, out.fillFrom = f, nil
	} else {
		out.FillValue = fillValue{fixed: make([]byte, c.to.Size)}.ndarray(c.to)
	}
	return out, nil
}

func (c *castValue) Encode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	return c.convert(a, in.DataType, c.to, c.encodeMap)
}

func (c *castValue) Decode(_ context.Context, a *NDArray, in ChunkSpec) (*NDArray, error) {
	out, err := c.convert(a, c.to, in.DataType, c.decodeMap)
	if err != nil {
		return nil, err
	}
	out.Shape = in.Shape
	return out, nil
}

// convert casts every element from one type to another.
func (c *castValue) convert(a *NDArray, from, to DataType, smap [][2]json.RawMessage) (*NDArray, error) {
	type mapping struct {
		key   numeric
		isNaN bool
		val   []byte
	}
	var maps []mapping
	for _, kv := range smap {
		kf, err := parseFillValue(kv[0], from)
		if err != nil {
			return nil, fmt.Errorf("cast_value scalar_map key %s: %w", kv[0], err)
		}
		vf, err := parseFillValue(kv[1], to)
		if err != nil {
			return nil, fmt.Errorf("cast_value scalar_map value %s: %w", kv[1], err)
		}
		k := readNumeric(from, kf.fixed)
		maps = append(maps, mapping{key: k, isNaN: k.isFloat && math.IsNaN(k.f), val: vf.fixed})
	}
	if len(maps) == 0 {
		if out, err, ok := c.convertBlocks(a, from, to); ok {
			return out, err
		}
	}
	n := elementCount(a)
	out := &NDArray{Shape: a.Shape, DataType: to, Data: make([]byte, n*to.Size)}
	for i := range n {
		v := readNumeric(from, a.Data[i*from.Size:])
		dst := out.Data[i*to.Size : (i+1)*to.Size]
		match := func(m mapping) bool {
			return (m.isNaN && v.isFloat && math.IsNaN(v.f)) || (!m.isNaN && numericEqual(v, m.key))
		}
		if k := slices.IndexFunc(maps, match); k >= 0 {
			copy(dst, maps[k].val)
			continue
		}
		if err := castOne(dst, v, to, c.rounding, c.outOfRange); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// convertBlocks is convert for the common casts without a scalar map, a
// block of elements at a time: floats to integers of whole bytes, and floats
// and integers of up to 32 bits, which float64 holds exactly, to float32 and
// float64. ok is false for other casts. Elements out of range are left to
// castOne.
func (c *castValue) convertBlocks(a *NDArray, from, to DataType) (out *NDArray, err error, ok bool) {
	wide := func(dt DataType) bool { return dt.Kind == KindFloat && dt.Size >= 4 }
	toInt := wide(from) && wholeInts(to)
	toFloat := wide(to) && (wide(from) || wholeInts(from) && from.Size <= 4) && (c.rounding == roundNearestEven || to.Size == 8)
	if !toInt && !toFloat {
		return nil, nil, false
	}
	n := elementCount(a)
	out = &NDArray{Shape: a.Shape, DataType: to, Data: make([]byte, n*to.Size)}
	var buf [filterBlock]float64
	low, high := 0.0, 0.0 // the range [low, high) of an integer type
	if toInt {
		lo, hi := intBounds(to)
		low, high = float64(lo), float64(hi)+1
	}
	for i := 0; i < n; i += filterBlock {
		x := buf[:min(filterBlock, n-i)]
		src, dst := a.Data[i*from.Size:], out.Data[i*to.Size:]
		loadReals(x, from, src)
		if toInt {
			roundBlock(x, c.rounding)
		}
		storeReals(dst, to, x)
		for k, v := range x {
			if toInt && v >= low && v < high || toFloat && (to.Size == 8 || math.Abs(v) <= math.MaxFloat32) {
				continue
			}
			if err := castOne(dst[k*to.Size:(k+1)*to.Size], readNumeric(from, src[k*from.Size:]), to, c.rounding, c.outOfRange); err != nil {
				return nil, err, true
			}
		}
	}
	return out, nil, true
}

func roundBlock(x []float64, mode roundingMode) {
	if mode == roundNearestEven {
		for i, v := range x {
			x[i] = math.RoundToEven(v)
		}
		return
	}
	for i, v := range x {
		x[i] = roundWith(v, mode)
	}
}

func numericEqual(a, b numeric) bool {
	if a.isFloat || b.isFloat {
		return a.float() == b.float()
	}
	if a.unsigned != b.unsigned {
		if a.unsigned {
			return b.i >= 0 && uint64(b.i) == a.u
		}
		return a.i >= 0 && uint64(a.i) == b.u
	}
	return a.bits() == b.bits()
}

// castOne converts one value with the given rounding and out-of-range rule.
func castOne(dst []byte, v numeric, to DataType, mode roundingMode, oor string) error {
	if to.Kind == KindFloat {
		f := intToFloat64(v, to.Size == 8, mode)
		var r float64
		switch ff := to.floatFormat(); {
		case ff != nil:
			b, _ := ff.encodeMode(f, mode, false)
			putUint(dst, b)
			r = ff.decode(b)
		case to.Size == 4:
			r32 := roundFloat32(f, mode)
			binary.LittleEndian.PutUint32(dst, math.Float32bits(r32))
			r = float64(r32)
		default:
			binary.LittleEndian.PutUint64(dst, math.Float64bits(f))
			r = f
		}
		// Finite values that overflow are errors unless out_of_range is
		// set, in which case they become Inf as NumPy's astype does.
		if oor == "" && !math.IsInf(f, 0) && !math.IsNaN(f) && (math.IsInf(r, 0) || math.IsNaN(r)) {
			return fmt.Errorf("zarr: cast_value: value %v out of range for %s", f, to.Name)
		}
		return nil
	}
	// Integer target. A float source is first rounded to an integer, or
	// wrapped, or left as the rounded float when out of range.
	lo, hi := intBounds(to)
	var inRange, below bool
	switch {
	case v.isFloat:
		if math.IsNaN(v.f) || math.IsInf(v.f, 0) {
			// Whatever out_of_range says (cast-value-rs 0.5).
			return fmt.Errorf("zarr: cast_value: %v cannot be cast to %s without a scalar_map entry", v.f, to.Name)
		}
		r := roundWith(v.f, mode)
		// float64(hi) rounds up to 2^63 and 2^64 for int64 and uint64,
		// which are out of range; hi+1 is exact either way.
		below, inRange = r < float64(lo), r >= float64(lo) && r < float64(hi)+1
		switch {
		case inRange && r < 0:
			v = numeric{i: int64(r)}
		case inRange:
			v = numeric{unsigned: true, u: uint64(r)}
		case oor == "wrap":
			// |m| < 2^64 converts exactly; negative values wrap
			// as two's complement.
			m := math.Mod(r, math.Ldexp(1, intBitsOf(to)))
			u := uint64(math.Abs(m))
			if m < 0 {
				u = -u
			}
			v = numeric{unsigned: true, u: u}
		default:
			v.f = r
		}
	case v.unsigned:
		inRange = v.u <= hi
	default:
		below = v.i < lo
		inRange = !below && (v.i < 0 || uint64(v.i) <= hi)
	}
	switch {
	case inRange || oor == "wrap":
		writeNumeric(to, dst, v)
	case oor == "clamp" && below:
		putInt(dst, lo)
	case oor == "clamp":
		putUint(dst, hi)
	default:
		return fmt.Errorf("zarr: cast_value: value %v out of range [%d, %d] of %s", v.float(), lo, hi, to.Name)
	}
	return nil
}

func intBitsOf(dt DataType) int {
	if dt.Bits != 0 {
		return dt.Bits
	}
	return 8 * dt.Size
}

// intToFloat64 returns v as a float64 for a cast to a floating-point
// type. Integers above 2^53 are rounded: with mode for a float64 target,
// and otherwise to odd (the last kept bit records whether any dropped bit
// was set), which the narrower target's rounding then turns into exactly
// what rounding the integer directly would give.
func intToFloat64(v numeric, toFloat64 bool, mode roundingMode) float64 {
	if v.isFloat {
		return v.f
	}
	neg, m := !v.unsigned && v.i < 0, v.u
	if !v.unsigned {
		m = uint64(v.i)
		if neg {
			m = -m
		}
	}
	shift := max(bits.Len64(m)-53, 0)
	kept, rest := m>>shift, m&(1<<shift-1)
	if rest != 0 {
		half := uint64(1) << (shift - 1)
		var up bool
		switch {
		case !toFloat64:
			kept |= 1
		case mode == roundNearestEven:
			up = rest > half || rest == half && kept&1 == 1
		case mode == roundNearestAway:
			up = rest >= half
		case mode == roundTowardsPositive:
			up = !neg
		case mode == roundTowardsNegative:
			up = neg
		}
		if up {
			kept++
		}
	}
	f := math.Ldexp(float64(kept), shift)
	if neg {
		f = -f
	}
	return f
}

// roundFloat32 converts to float32 with the given rounding. Overflow is
// judged on the rounded value: from 2^128 on, every mode overflows.
func roundFloat32(f float64, mode roundingMode) float32 {
	if math.Abs(f) >= 0x1p128 {
		return float32(math.Copysign(math.Inf(1), f))
	}
	r := float32(f)
	if mode == roundNearestEven || math.IsNaN(f) || math.IsInf(f, 0) || float64(r) == f {
		return r
	}
	// Step to the neighbour in the requested direction.
	lo, hi := r, r
	if float64(r) < f {
		hi = math.Nextafter32(r, float32(math.Inf(1)))
	} else {
		lo = math.Nextafter32(r, float32(math.Inf(-1)))
	}
	switch mode {
	case roundTowardsZero:
		if f > 0 {
			return lo
		}
		return hi
	case roundTowardsPositive:
		return hi
	case roundTowardsNegative:
		return lo
	case roundNearestAway:
		// Past MaxFloat32 the next step is 2^128, which then overflows.
		fl, fh := max(float64(lo), -0x1p128), min(float64(hi), 0x1p128)
		dl, dh := f-fl, fh-f
		if dl < dh {
			return lo
		}
		if dh < dl || f > 0 {
			return hi
		}
		return lo
	}
	return r
}

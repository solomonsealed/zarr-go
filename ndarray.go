package zarr

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"reflect"
	"runtime"
	"strings"
	"time"
	"unicode/utf8"
	"unsafe"
)

// NDArray is an N-dimensional array in C (row-major) order.
type NDArray struct {
	Shape    []uint64
	DataType DataType
	// Data holds fixed-size elements, little-endian, DataType.Size bytes
	// each (see DataType for the layout of each kind).
	Data []byte
	// Strings holds the elements of variable-length (string/bytes) types. Those
	// that were read can share memory with their neighbours, up to 4 KiB. To keep
	// a few of many, use strings.Clone.
	Strings []string
}

func numElements(shape []uint64) uint64 {
	n := uint64(1)
	for _, s := range shape {
		n *= s
	}
	return n
}

// countElements is numElements for shapes not yet checked: ok is false if
// the count overflows uint64. A zero length makes it 0 whatever the others.
func countElements(shape []uint64) (n uint64, ok bool) {
	n = 1
	for _, s := range shape {
		if s == 0 {
			return 0, true
		}
	}
	for _, s := range shape {
		hi, lo := bits.Mul64(n, s)
		if hi != 0 {
			return 0, false
		}
		n = lo
	}
	return n, true
}

// fitsInMemory reports whether an array of the given shape and type has
// a byte size that fits in an int, so that numElements and the sizes
// derived from it cannot overflow.
func fitsInMemory(shape []uint64, dt DataType) bool {
	return sizeAtMost(shape, dt, math.MaxInt)
}

// maxAlloc is the size in bytes of the largest selection read or written:
// half of the Go runtime's limit (runtime.maxAlloc, the size of the heap's
// address space; an int's range on 32-bit platforms), beyond which make
// panics instead of failing. Chunks are handled in a pool, which turns
// such a panic into an error, so their size is checked only against an
// int's range (fitsInMemory).
var maxAlloc = func() uint64 {
	switch {
	case bits.UintSize == 32:
		return math.MaxInt
	case runtime.GOARCH == "wasm":
		return 1 << 31
	case runtime.GOOS == "ios" && runtime.GOARCH == "arm64":
		return 1 << 39
	}
	return 1 << 47
}()

// canAllocate reports whether an array of the given shape and type is at
// most maxAlloc bytes, so that it can be allocated without a panic.
func canAllocate(shape []uint64, dt DataType) bool {
	return sizeAtMost(shape, dt, maxAlloc)
}

func sizeAtMost(shape []uint64, dt DataType, limit uint64) bool {
	n := uint64(max(dt.Size, 1))
	if dt.Variable() {
		n = 16 // a string header
	}
	for _, s := range shape {
		hi, lo := bits.Mul64(n, s)
		if hi != 0 || lo > limit {
			return false
		}
		n = lo
	}
	return true
}

// fillValue is one element in the in-memory representation.
type fillValue struct {
	fixed []byte // fixed-size types
	str   string // variable-length types
}

func (f fillValue) ndarray(dt DataType) *NDArray {
	n := &NDArray{Shape: []uint64{}, DataType: dt}
	if dt.Variable() {
		n.Strings = []string{f.str}
	} else {
		n.Data = append([]byte(nil), f.fixed...)
	}
	return n
}

func fillOf(n *NDArray) fillValue {
	if n == nil {
		return fillValue{}
	}
	if n.DataType.Variable() {
		if len(n.Strings) == 0 {
			return fillValue{}
		}
		return fillValue{str: n.Strings[0]}
	}
	return fillValue{fixed: n.Data[:n.DataType.Size]}
}

func newFilled(shape []uint64, dt DataType, fill fillValue) *NDArray {
	out := newZeroed(shape, dt)
	switch {
	case dt.Variable() && fill.str != "":
		for i := range out.Strings {
			out.Strings[i] = fill.str
		}
	case !allZero(fill.fixed):
		fillBytes(out.Data, fill.fixed)
	}
	return out
}

// newZeroed returns an array of zeros, or of empty strings. Its memory is not
// touched if it comes fresh from the system.
func newZeroed(shape []uint64, dt DataType) *NDArray {
	n := numElements(shape)
	out := &NDArray{Shape: append([]uint64{}, shape...), DataType: dt}
	if dt.Variable() {
		out.Strings = make([]string, n)
	} else {
		out.Data = make([]byte, n*uint64(dt.Size))
	}
	return out
}

func allZero(b []byte) bool {
	for _, x := range b {
		if x != 0 {
			return false
		}
	}
	return true
}

// fillBytes repeats elem over buf.
func fillBytes(buf, elem []byte) {
	if allZero(elem) || len(buf) == 0 {
		clear(buf)
		return
	}
	copy(buf, elem)
	// Doubling copy fills the buffer in O(log n) copy calls.
	for filled := len(elem); filled < len(buf); filled *= 2 {
		copy(buf[filled:], buf[:filled])
	}
}

// Len returns the number of elements.
func (n *NDArray) Len() int { return int(numElements(n.Shape)) }

// Clone returns a deep copy.
func (n *NDArray) Clone() *NDArray {
	return &NDArray{
		Shape:    append([]uint64{}, n.Shape...),
		DataType: n.DataType,
		Data:     append([]byte(nil), n.Data...),
		Strings:  append([]string(nil), n.Strings...),
	}
}

// Reshape returns the array viewed with another shape of the same size
// (the data is shared).
func (n *NDArray) Reshape(shape []uint64) (*NDArray, error) {
	have, ok1 := countElements(n.Shape)
	want, ok2 := countElements(shape)
	if !ok1 || !ok2 || have != want {
		return nil, fmt.Errorf("zarr: cannot reshape %v to %v", n.Shape, shape)
	}
	return &NDArray{Shape: append([]uint64{}, shape...), DataType: n.DataType, Data: n.Data, Strings: n.Strings}, nil
}

// validate checks that the data matches the shape and type.
func (n *NDArray) validate() error {
	if !fitsInMemory(n.Shape, n.DataType) {
		return fmt.Errorf("zarr: shape %v of %s is too large", n.Shape, n.DataType.Name)
	}
	want := numElements(n.Shape)
	if n.DataType.Variable() {
		if uint64(len(n.Strings)) != want {
			return fmt.Errorf("zarr: %d strings for shape %v", len(n.Strings), n.Shape)
		}
		return nil
	}
	if uint64(len(n.Data)) != want*uint64(n.DataType.Size) {
		return fmt.Errorf("zarr: %d bytes for shape %v of %s (%d-byte elements)", len(n.Data), n.Shape, n.DataType.Name, n.DataType.Size)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Reading values

func getUint(b []byte, size int) uint64 {
	var v uint64
	for i := size - 1; i >= 0; i-- {
		v = v<<8 | uint64(b[i])
	}
	return v
}

func putUint(b []byte, v uint64) {
	for i := range b {
		b[i] = byte(v >> (8 * i))
	}
}

func putInt(b []byte, v int64) { putUint(b, uint64(v)) }

// intAt reads a signed integer of the given size and significant bits.
func intAt(b []byte, size, bits int) int64 {
	v := getUint(b, size)
	if bits == 0 {
		bits = 8 * size
	}
	shift := 64 - bits
	return int64(v<<shift) >> shift
}

func uintAt(b []byte, size, bits int) uint64 {
	v := getUint(b, size)
	if bits != 0 {
		v &= 1<<bits - 1
	}
	return v
}

// floatAt reads one float component of type dt (a float type, or the
// component type of a complex type).
func floatAt(dt DataType, b []byte) float64 {
	size := dt.componentSize()
	if f := dt.floatFormat(); f != nil {
		return f.decode(getUint(b, size))
	}
	if size == 4 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(b))
}

// loadNumbers sets x to len(x) elements of type dt from b, converted to T from
// what intAt, uintAt or floatAt gives for each. Of complex numbers it reads the
// real and imaginary parts.
func loadNumbers[T Number](x []T, dt DataType, b []byte) {
	unsigned := dt.Kind == KindUint
	switch size := dt.componentSize(); {
	case dt.Kind == KindFloat || dt.Kind == KindComplex:
		loadFloats(x, dt, b)
	case size == 1 && unsigned:
		loadInts[T, uint8](x, dt, b)
	case size == 1:
		loadInts[T, int8](x, dt, b)
	case size == 2 && unsigned:
		loadInts[T, uint16](x, dt, b)
	case size == 2:
		loadInts[T, int16](x, dt, b)
	case size == 4 && unsigned:
		loadInts[T, uint32](x, dt, b)
	case size == 4:
		loadInts[T, int32](x, dt, b)
	case unsigned:
		loadInts[T, uint64](x, dt, b)
	default:
		loadInts[T, int64](x, dt, b)
	}
}

func loadInts[T Number, I int8 | int16 | int32 | int64 | uint8 | uint16 | uint32 | uint64](x []T, dt DataType, b []byte) {
	size := int(unsafe.Sizeof(I(0)))
	unused := (8*size - intBitsOf(dt)) & 7 // bits, in the types of less than a byte
	for i := range x {
		var v I
		switch b := b[i*size:]; size {
		case 1:
			v = I(b[0])
		case 2:
			v = I(binary.LittleEndian.Uint16(b))
		case 4:
			v = I(binary.LittleEndian.Uint32(b))
		case 8:
			v = I(binary.LittleEndian.Uint64(b))
		}
		x[i] = T(v << unused >> unused)
	}
}

// loadFloats converts float32 numbers by way of float64 even if T is float32,
// as floatAt does: signaling NaNs become quiet.
func loadFloats[T Number](x []T, dt DataType, b []byte) {
	size := dt.componentSize()
	switch ff := dt.floatFormat(); {
	case ff != nil:
		for i := range x {
			x[i] = T(ff.decode(getUint(b[i*size:], size)))
		}
	case size == 4:
		for i := range x {
			x[i] = T(float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))))
		}
	default:
		for i := range x {
			x[i] = T(math.Float64frombits(binary.LittleEndian.Uint64(b[8*i:])))
		}
	}
}

// storeFloats writes x to b as floats of type dt, or as real and imaginary
// parts of complex numbers, as putFloat does each.
func storeFloats[T float32 | float64](b []byte, dt DataType, x []T) {
	size := dt.componentSize()
	switch ff := dt.floatFormat(); {
	case ff != nil:
		for i, v := range x {
			putUint(b[i*size:(i+1)*size], ff.encode(float64(v)))
		}
	case size == 4:
		for i, v := range x {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(float64(v))))
		}
	default:
		for i, v := range x {
			binary.LittleEndian.PutUint64(b[8*i:], math.Float64bits(float64(v)))
		}
	}
}

// Values returns the elements as a typed slice:
//
//   - bool: []bool
//   - int8 … int64: []int8 … []int64; int2 and int4: []int8
//   - uint8 … uint64: []uint8 … []uint64; uint2 and uint4: []uint8
//   - float32 and all narrower floats (float16, bfloat16, float8_*, …): []float32
//   - float64: []float64
//   - complex64 and narrower complex types: []complex64; complex128: []complex128
//   - numpy.datetime64 / timedelta64: []int64 (counts of the unit; see Times)
//   - string, fixed_length_utf32: []string
//   - bytes (variable length): []string holding the raw bytes
//   - raw and fixed-length bytes: [][]byte (null_terminated_bytes without
//     trailing NULs)
//   - struct: []map[string]any with each field's value as above
func (n *NDArray) Values() (any, error) {
	if err := n.validate(); err != nil {
		return nil, err
	}
	dt, d, cnt := n.DataType, n.Data, n.Len()
	es := dt.Size
	switch dt.Kind {
	case KindBool:
		out := make([]bool, cnt)
		for i := range out {
			out[i] = d[i] != 0
		}
		return out, nil
	case KindInt, KindDatetime, KindTimedelta:
		switch es {
		case 1:
			return Convert[int8](n)
		case 2:
			return Convert[int16](n)
		case 4:
			return Convert[int32](n)
		case 8:
			return Convert[int64](n)
		}
	case KindUint:
		switch es {
		case 1:
			return Convert[uint8](n)
		case 2:
			return Convert[uint16](n)
		case 4:
			return Convert[uint32](n)
		case 8:
			return Convert[uint64](n)
		}
	case KindFloat:
		if dt.Name == "float64" {
			return Convert[float64](n)
		}
		return Convert[float32](n)
	case KindComplex:
		if es == 16 {
			out := make([]complex128, cnt)
			loadNumbers(components[float64](out), dt, d)
			return out, nil
		}
		out := make([]complex64, cnt)
		loadNumbers(components[float32](out), dt, d)
		return out, nil
	case KindString, KindBytes:
		return append([]string(nil), n.Strings...), nil
	case KindFixedString:
		out := make([]string, cnt)
		for i := range out {
			out[i] = utf32String(d[i*es : (i+1)*es])
		}
		return out, nil
	case KindRaw, KindFixedBytes:
		out := make([][]byte, cnt)
		for i := range out {
			b := d[i*es : (i+1)*es]
			if dt.Name == "null_terminated_bytes" {
				b = bytes.TrimRight(b, "\x00")
			}
			out[i] = append([]byte(nil), b...)
		}
		return out, nil
	case KindStruct:
		fields := make([]any, len(dt.Fields))
		for j, f := range dt.Fields {
			fa, err := n.Field(f.Name)
			if err != nil {
				return nil, err
			}
			if fields[j], err = fa.Values(); err != nil {
				return nil, err
			}
		}
		out := make([]map[string]any, cnt)
		for i := range out {
			m := make(map[string]any, len(dt.Fields))
			for j, f := range dt.Fields {
				m[f.Name] = reflect.ValueOf(fields[j]).Index(i).Interface()
			}
			out[i] = m
		}
		return out, nil
	}
	return nil, fmt.Errorf("%w: values of %s", ErrUnsupported, dt.Name)
}

func utf32String(b []byte) string {
	// numpy strips trailing NULs only; embedded ones are kept. The text
	// ends with the code point that holds the last byte that is not zero.
	end := (len(bytes.TrimRight(b, "\x00")) + 3) &^ 3
	var sb strings.Builder
	sb.Grow(end / 4)
	for j := 0; j < end && j+4 <= len(b); j += 4 {
		sb.WriteRune(rune(binary.LittleEndian.Uint32(b[j:])))
	}
	return sb.String()
}

// Field returns one field of a struct array as an array of its own.
func (n *NDArray) Field(name string) (*NDArray, error) {
	f, ok := n.DataType.Field(name)
	if !ok {
		return nil, fmt.Errorf("zarr: %s has no field %q", n.DataType.Name, name)
	}
	if err := n.validate(); err != nil {
		return nil, err
	}
	cnt, es, fs := n.Len(), n.DataType.Size, f.Type.Size
	out := &NDArray{Shape: append([]uint64{}, n.Shape...), DataType: f.Type, Data: make([]byte, cnt*fs)}
	for i := 0; i < cnt; i++ {
		copy(out.Data[i*fs:(i+1)*fs], n.Data[i*es+f.Offset:])
	}
	return out, nil
}

// Times returns the elements of a datetime64 array as times (UTC);
// NaT becomes the zero time. Calendar units ("Y", "M") are supported.
// Units below a nanosecond are rounded down to the nanosecond, as NumPy
// casts them; times beyond about 146 billion years from 1970 are refused.
func (n *NDArray) Times() ([]time.Time, error) {
	if n.DataType.Kind != KindDatetime {
		return nil, fmt.Errorf("zarr: Times on a %s array", n.DataType.Name)
	}
	vals, err := n.Values()
	if err != nil {
		return nil, err
	}
	out := make([]time.Time, n.Len())
	for i, v := range vals.([]int64) {
		if v == math.MinInt64 {
			continue
		}
		t, err := datetimeToTime(v, n.DataType)
		if err != nil {
			return nil, fmt.Errorf("zarr: element %d: %w", i, err)
		}
		out[i] = t
	}
	return out, nil
}

// unitLength returns the length of a unit of a second or more in seconds
// (secs), or the number of a shorter unit in a second (per); both are 0
// for calendar and generic units.
func unitLength(u string) (secs, per int64) {
	switch u {
	case "W":
		return 7 * 86400, 0
	case "D":
		return 86400, 0
	case "h":
		return 3600, 0
	case "m":
		return 60, 0
	case "s":
		return 1, 0
	case "ms":
		return 0, 1e3
	case "us", "μs":
		return 0, 1e6
	case "ns":
		return 0, 1e9
	case "ps":
		return 0, 1e12
	case "fs":
		return 0, 1e15
	case "as":
		return 0, 1e18
	}
	return 0, 0
}

// maxUnixSeconds bounds the times converted (about 146 billion years
// either side of 1970), within which time.Time computes dates correctly.
const maxUnixSeconds = 1 << 62

// timeUnitName names a datetime or timedelta unit with its scale factor,
// as NumPy does ("ps", "2s").
func timeUnitName(dt DataType) string {
	if dt.ScaleFactor > 1 {
		return fmt.Sprintf("%d%s", dt.ScaleFactor, dt.Unit)
	}
	return dt.Unit
}

func datetimeToTime(v int64, dt DataType) (time.Time, error) {
	scale, u := int64(dt.ScaleFactor), dt.Unit
	secs, per := unitLength(u)
	outside := func() error {
		return fmt.Errorf("count %d in units of %s is outside the times converted (about 146 billion years either side of 1970)", v, timeUnitName(dt))
	}
	switch {
	case u == "Y" || u == "M":
		n, ok := mulInt64(v, scale)
		years, months := n, int64(0)
		if u == "M" {
			years, months = floorDiv(n, 12), floorMod(n, 12)
		}
		if !ok || years < -maxUnixSeconds/(366*86400) || years > maxUnixSeconds/(366*86400) {
			return time.Time{}, outside()
		}
		return time.Date(1970+int(years), time.Month(months+1), 1, 0, 0, 0, 0, time.UTC), nil
	case secs > 0:
		n, ok := mulInt64(v, scale)
		sec, ok2 := mulInt64(n, secs)
		if !ok || !ok2 || sec < -maxUnixSeconds || sec > maxUnixSeconds {
			return time.Time{}, outside()
		}
		return time.Unix(sec, 0).UTC(), nil
	case per > 0:
		sec, rem, ok := mulAddDivMod(v, scale, 0, per)
		if !ok || sec < -maxUnixSeconds || sec > maxUnixSeconds {
			return time.Time{}, outside()
		}
		// rem is in [0, per): rounding down to nanoseconds floors.
		if per <= 1e9 {
			return time.Unix(sec, rem*(1e9/per)).UTC(), nil
		}
		return time.Unix(sec, rem/(per/1e9)).UTC(), nil
	}
	return time.Time{}, fmt.Errorf("%w: datetime unit %q", ErrUnsupported, dt.Unit)
}

// timeToDatetime returns the count of dt's units from 1970 to t, rounded
// down as NumPy converts times between units. A count beyond int64, or
// equal to NaT's, is an error.
func timeToDatetime(t time.Time, dt DataType) (int64, error) {
	if t.IsZero() {
		return math.MinInt64, nil
	}
	t = t.UTC()
	scale, u := int64(dt.ScaleFactor), dt.Unit
	secs, per := unitLength(u)
	var v int64
	switch {
	case u == "Y":
		v = floorDiv(int64(t.Year())-1970, scale)
	case u == "M":
		v = floorDiv((int64(t.Year())-1970)*12+int64(t.Month()-1), scale)
	case secs > 0:
		v = floorDiv(floorDiv(t.Unix(), secs), scale)
	case per > 0:
		ns := int64(t.Nanosecond())
		var sub int64 // the units in t's fraction of a second
		if per <= 1e9 {
			sub = ns / (1e9 / per)
		} else {
			sub = ns * (per / 1e9)
		}
		var ok bool
		if v, _, ok = mulAddDivMod(t.Unix(), per, sub, scale); !ok {
			return 0, fmt.Errorf("time %s is too far from 1970 for units of %s", t.Format(time.RFC3339Nano), timeUnitName(dt))
		}
	default:
		return 0, fmt.Errorf("%w: datetime unit %q", ErrUnsupported, dt.Unit)
	}
	if v == math.MinInt64 {
		return 0, fmt.Errorf("time %s in units of %s is NaT's count", t.Format(time.RFC3339Nano), timeUnitName(dt))
	}
	return v, nil
}

// Float64s returns the elements of a real numeric or bool array converted to
// float64.
func (n *NDArray) Float64s() ([]float64, error) { return Convert[float64](n) }

// Number is the set of Go numeric types Convert can produce.
type Number interface {
	~int8 | ~int16 | ~int32 | ~int64 | ~int | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uint | ~float32 | ~float64
}

// Convert returns the elements of a real numeric or bool array converted to
// T with Go conversion semantics. Integer sources convert exactly (no
// round-trip through float64); float to integer conversion of NaN or
// out-of-range values is implementation-defined, as in Go.
func Convert[T Number](n *NDArray) ([]T, error) {
	if err := n.validate(); err != nil {
		return nil, err
	}
	dt, out := n.DataType, make([]T, n.Len())
	switch dt.Kind {
	case KindBool:
		for i, b := range n.Data {
			if b != 0 {
				out[i] = 1
			}
		}
	case KindInt, KindUint, KindFloat, KindDatetime, KindTimedelta:
		loadNumbers(out, dt, n.Data)
	default:
		if len(out) > 0 {
			return nil, fmt.Errorf("%w: cannot convert %s to float64", ErrUnsupported, dt.Name)
		}
	}
	return out, nil
}

// ---------------------------------------------------------------------------
// Building arrays

// Scalar is the set of Go element types FromSlice accepts.
type Scalar interface {
	~bool | ~int8 | ~int16 | ~int32 | ~int64 | ~int | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uint |
		~float32 | ~float64 | ~complex64 | ~complex128
}

// FromSlice wraps Go values (C order) as an NDArray of the matching Zarr
// data type: bool, int8 … uint64, float32, float64, complex64, complex128
// (int and uint map to int64 and uint64). Named types such as
// "type Celsius float32" are accepted. Use FromValues for other data types.
func FromSlice[T Scalar](shape []uint64, values []T) (*NDArray, error) {
	var name string
	switch reflect.TypeFor[T]().Kind() {
	case reflect.Bool:
		name = "bool"
	case reflect.Int8:
		name = "int8"
	case reflect.Int16:
		name = "int16"
	case reflect.Int32:
		name = "int32"
	case reflect.Int64, reflect.Int:
		name = "int64"
	case reflect.Uint8:
		name = "uint8"
	case reflect.Uint16:
		name = "uint16"
	case reflect.Uint32:
		name = "uint32"
	case reflect.Uint64, reflect.Uint:
		name = "uint64"
	case reflect.Float32:
		name = "float32"
	case reflect.Float64:
		name = "float64"
	case reflect.Complex64:
		name = "complex64"
	case reflect.Complex128:
		name = "complex128"
	}
	return FromValues(shape, MustDataType(name), values)
}

// FromStrings wraps strings (C order) as an NDArray of the "string" type.
func FromStrings(shape []uint64, values []string) (*NDArray, error) {
	return FromValues(shape, DataType{Name: "string", Kind: KindString}, values)
}

// FromValues builds an NDArray of type dt from Go values in C order. It
// accepts, per data type:
//
//   - numeric and bool types: a slice of any Go numeric or bool type
//     (including named types); values must be representable (integers in
//     range and integral, or rounded to nearest-even for narrow floats)
//   - complex types: []complex64 or []complex128 (or real slices)
//   - numpy.datetime64: []int64 counts or []time.Time (zero time is NaT),
//     rounded down to the unit as NumPy casts them; numpy.timedelta64:
//     []int64 counts or []time.Duration (exact multiples of the unit).
//     Counts beyond int64, or equal to NaT's, are refused.
//   - string, fixed_length_utf32: []string; null_terminated_bytes,
//     raw_bytes, rN, bytes: [][]byte or []string
//   - struct: []map[string]any (missing fields are zero) or [][]byte of
//     packed elements
func FromValues(shape []uint64, dt DataType, values any) (*NDArray, error) {
	rv := reflect.ValueOf(values)
	if rv.Kind() != reflect.Slice {
		return nil, fmt.Errorf("zarr: FromValues needs a slice, got %T", values)
	}
	cnt := rv.Len()
	if want, ok := countElements(shape); !ok || uint64(cnt) != want {
		return nil, fmt.Errorf("zarr: %d values for shape %v", cnt, shape)
	}
	out := &NDArray{Shape: append([]uint64{}, shape...), DataType: dt}
	if dt.Variable() {
		out.Strings = make([]string, cnt)
		for i := range cnt {
			s, err := stringValue(rv.Index(i))
			if err != nil {
				return nil, err
			}
			if dt.Kind == KindString && !utf8.ValidString(s) {
				return nil, fmt.Errorf("%w: string %q", ErrNotUTF8, s)
			}
			out.Strings[i] = s
		}
		return out, nil
	}
	out.Data = make([]byte, cnt*dt.Size)
	if setNumbers(out.Data, dt, rv) {
		return out, nil
	}
	for i := range cnt {
		if err := setElement(out.Data[i*dt.Size:(i+1)*dt.Size], dt, rv.Index(i)); err != nil {
			return nil, fmt.Errorf("zarr: element %d: %w", i, err)
		}
	}
	return out, nil
}

// setNumbers encodes the slice v into b, an array of type dt, as setElement
// does each element. It returns false, and leaves b alone, if elements have to
// be checked, or are not plain numbers.
func setNumbers(b []byte, dt DataType, v reflect.Value) bool {
	elem := v.Type().Elem()
	kind := elem.Kind()
	isInt, isUint := kind >= reflect.Int && kind <= reflect.Int64, kind >= reflect.Uint && kind <= reflect.Uint64
	switch {
	case kind == reflect.Float32 && dt.Kind == KindFloat, kind == reflect.Complex64 && dt.Kind == KindComplex:
		storeFloats(b, dt, elementsAs[float32](v))
	case kind == reflect.Float64 && dt.Kind == KindFloat, kind == reflect.Complex128 && dt.Kind == KindComplex:
		storeFloats(b, dt, elementsAs[float64](v))
	case !littleEndian || int(elem.Size()) != dt.Size || dt.Bits != 0:
		return false
	case kind == reflect.Bool && dt.Kind == KindBool, isInt && dt.Kind == KindInt, isUint && dt.Kind == KindUint,
		isInt && (dt.Kind == KindDatetime || dt.Kind == KindTimedelta) && elem != reflect.TypeFor[time.Duration]():
		copy(b, elementsAs[byte](v))
	default:
		return false
	}
	return true
}

func stringValue(v reflect.Value) (string, error) {
	switch {
	case v.Kind() == reflect.String:
		return v.String(), nil
	case v.Kind() == reflect.Slice && v.Type().Elem().Kind() == reflect.Uint8:
		return string(v.Bytes()), nil
	case v.Kind() == reflect.Interface && !v.IsNil():
		return stringValue(v.Elem())
	}
	return "", fmt.Errorf("zarr: %s is not a string or []byte", v.Type())
}

var int64Type = MustDataType("int64")

// setElement encodes one Go value as an element of dt into b.
func setElement(b []byte, dt DataType, v reflect.Value) error {
	if v.Kind() == reflect.Interface {
		if v.IsNil() {
			clear(b)
			return nil
		}
		v = v.Elem()
	}
	switch dt.Kind {
	case KindBool:
		if v.Kind() == reflect.Bool {
			if v.Bool() {
				b[0] = 1
			} else {
				b[0] = 0
			}
			return nil
		}
		f, ok := numberOf(v)
		if !ok {
			return fmt.Errorf("cannot store %s as bool", v.Type())
		}
		b[0] = 0
		if f != 0 {
			b[0] = 1
		}
		return nil
	case KindInt, KindUint:
		return setInteger(b, dt, v)
	case KindDatetime, KindTimedelta:
		switch x := v.Interface().(type) {
		case time.Time:
			n, err := timeToDatetime(x, dt)
			if err != nil {
				return err
			}
			putInt(b, n)
			return nil
		case time.Duration:
			n, err := durationToCount(x, dt)
			if err != nil {
				return err
			}
			putInt(b, n)
			return nil
		}
		return setInteger(b, int64Type, v)
	case KindFloat:
		f, ok := numberOf(v)
		if !ok {
			return fmt.Errorf("cannot store %s as %s", v.Type(), dt.Name)
		}
		putFloat(b, dt, f)
		return nil
	case KindComplex:
		var c complex128
		switch v.Kind() {
		case reflect.Complex64, reflect.Complex128:
			c = v.Complex()
		default:
			f, ok := numberOf(v)
			if !ok {
				return fmt.Errorf("cannot store %s as %s", v.Type(), dt.Name)
			}
			c = complex(f, 0)
		}
		h := dt.Size / 2
		putFloat(b[:h], dt, real(c))
		putFloat(b[h:], dt, imag(c))
		return nil
	case KindFixedString:
		s, err := stringValue(v)
		if err != nil {
			return err
		}
		if !utf8.ValidString(s) {
			return fmt.Errorf("%w: string %q", ErrNotUTF8, s)
		}
		clear(b)
		i := 0
		for _, r := range s {
			if i+4 > len(b) {
				return fmt.Errorf("string %q longer than %d characters", s, len(b)/4)
			}
			binary.LittleEndian.PutUint32(b[i:], uint32(r))
			i += 4
		}
		return nil
	case KindRaw, KindFixedBytes:
		s, err := stringValue(v)
		if err != nil {
			return err
		}
		if len(s) > len(b) {
			return fmt.Errorf("%d bytes do not fit %s of %d bytes", len(s), dt.Name, len(b))
		}
		clear(b)
		copy(b, s)
		return nil
	case KindStruct:
		if s, err := stringValue(v); err == nil {
			if len(s) != len(b) {
				return fmt.Errorf("packed struct element has %d bytes, want %d", len(s), len(b))
			}
			copy(b, s)
			return nil
		}
		if v.Kind() != reflect.Map || v.Type().Key().Kind() != reflect.String {
			return fmt.Errorf("cannot store %s as a struct", v.Type())
		}
		clear(b)
		for _, k := range v.MapKeys() {
			f, ok := dt.Field(k.String())
			if !ok {
				return fmt.Errorf("struct has no field %q", k.String())
			}
			if err := setElement(b[f.Offset:f.Offset+f.Type.Size], f.Type, v.MapIndex(k)); err != nil {
				return fmt.Errorf("field %q: %w", f.Name, err)
			}
		}
		return nil
	}
	return fmt.Errorf("%w: values of %s", ErrUnsupported, dt.Name)
}

// durationToCount returns d as a count of dt's units, which must divide
// it exactly.
func durationToCount(d time.Duration, dt DataType) (int64, error) {
	// A unit is num/den nanoseconds.
	num, den := int64(0), int64(1)
	switch secs, per := unitLength(dt.Unit); {
	case secs > 0:
		num = secs * 1e9
	case per > 0 && per <= 1e9:
		num = 1e9 / per
	case per > 0:
		num, den = 1, per/1e9
	default:
		return 0, fmt.Errorf("%w: timedelta unit %q from a Duration", ErrUnsupported, dt.Unit)
	}
	x, ok := mulInt64(int64(d), den) // d in units of 1/den ns
	if !ok {
		return 0, fmt.Errorf("duration %v is too long for units of %s", d, timeUnitName(dt))
	}
	step, ok := mulInt64(num, int64(dt.ScaleFactor))
	if x == 0 {
		return 0, nil
	}
	if !ok || x%step != 0 { // a step beyond int64 divides only 0
		return 0, fmt.Errorf("duration %v is not a multiple of %s", d, timeUnitName(dt))
	}
	if x/step == math.MinInt64 {
		return 0, fmt.Errorf("duration %v in units of %s is NaT's count", d, timeUnitName(dt))
	}
	return x / step, nil
}

// mulInt64 returns a*b, or false if it overflows int64.
func mulInt64(a, b int64) (int64, bool) {
	abs := func(x int64) uint64 {
		if x < 0 {
			return uint64(-x) // -MinInt64 wraps to MinInt64, whose uint64 is 2^63
		}
		return uint64(x)
	}
	hi, lo := bits.Mul64(abs(a), abs(b))
	switch {
	case hi != 0:
		return 0, false
	case (a < 0) != (b < 0):
		if lo > 1<<63 {
			return 0, false
		}
		return int64(-lo), true
	case lo > math.MaxInt64:
		return 0, false
	}
	return int64(lo), true
}

// mulAddDivMod returns floor((a*b + c) / d) and the remainder, in [0, d),
// for d > 0, or false if the quotient overflows int64. a*b + c may
// overflow: then it is computed with math/big.
func mulAddDivMod(a, b, c, d int64) (q, r int64, ok bool) {
	if p, ok := mulInt64(a, b); ok {
		if s := p + c; (c >= 0) == (s >= p) {
			return floorDiv(s, d), floorMod(s, d), true
		}
	}
	x, m := new(big.Int).Mul(big.NewInt(a), big.NewInt(b)), new(big.Int)
	x.Add(x, big.NewInt(c))
	x.DivMod(x, big.NewInt(d), m) // Euclidean: m >= 0
	if !x.IsInt64() {
		return 0, 0, false
	}
	return x.Int64(), m.Int64(), true
}

// floorDiv returns a/b rounded down, for b > 0.
func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b < 0 {
		q--
	}
	return q
}

// floorMod returns a mod b in [0, b), for b > 0.
func floorMod(a, b int64) int64 {
	r := a % b
	if r < 0 {
		r += b
	}
	return r
}

func numberOf(v reflect.Value) (float64, bool) {
	switch v.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return float64(v.Int()), true
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return float64(v.Uint()), true
	case reflect.Float32, reflect.Float64:
		return v.Float(), true
	case reflect.Bool:
		if v.Bool() {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

// setInteger stores an integer value, checking its range.
func setInteger(b []byte, dt DataType, v reflect.Value) error {
	bits := dt.Bits
	if bits == 0 {
		bits = 8 * dt.Size
	}
	var lo, hi int64
	var uhi uint64
	if dt.Kind == KindUint || dt.Kind == KindBool {
		uhi = math.MaxUint64 >> (64 - bits)
	} else {
		lo, hi = -1<<(bits-1), 1<<(bits-1)-1
	}
	store := func(u uint64) {
		if dt.Bits != 0 {
			u &= 1<<dt.Bits - 1
		}
		putUint(b, u)
	}
	switch v.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		x := v.Int()
		if dt.Kind == KindUint {
			if x < 0 || uint64(x) > uhi {
				return fmt.Errorf("%d out of range for %s", x, dt.Name)
			}
		} else if x < lo || x > hi {
			return fmt.Errorf("%d out of range for %s", x, dt.Name)
		}
		store(uint64(x))
		return nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		x := v.Uint()
		if (dt.Kind == KindUint && x > uhi) || (dt.Kind != KindUint && x > uint64(hi)) {
			return fmt.Errorf("%d out of range for %s", x, dt.Name)
		}
		store(x)
		return nil
	case reflect.Bool:
		store(map[bool]uint64{false: 0, true: 1}[v.Bool()])
		return nil
	case reflect.Float32, reflect.Float64:
		f := v.Float()
		if f != math.Trunc(f) || math.IsNaN(f) {
			return fmt.Errorf("%v is not an integer", f)
		}
		// The upper bounds as float64 round up to 2^64 and 2^63, which
		// are out of range; adding 1 keeps them exact.
		if dt.Kind == KindUint {
			if f < 0 || f >= float64(uhi)+1 {
				return fmt.Errorf("%v out of range for %s", f, dt.Name)
			}
			store(uint64(f))
		} else {
			if f < float64(lo) || f >= float64(hi)+1 {
				return fmt.Errorf("%v out of range for %s", f, dt.Name)
			}
			store(uint64(int64(f)))
		}
		return nil
	}
	return fmt.Errorf("cannot store %s as %s", v.Type(), dt.Name)
}

// putFloat stores f as one float component of dt.
func putFloat(b []byte, dt DataType, f float64) {
	size := dt.componentSize()
	if ff := dt.floatFormat(); ff != nil {
		putUint(b[:size], ff.encode(f))
		return
	}
	if size == 4 {
		binary.LittleEndian.PutUint32(b, math.Float32bits(float32(f)))
		return
	}
	binary.LittleEndian.PutUint64(b, math.Float64bits(f))
}

// ---------------------------------------------------------------------------
// JSON

// MarshalJSON encodes {"shape": [...], "dtype": "...", "data": [...]}
// with data flattened in C order. NaN and infinite floats, which JSON
// cannot represent, are encoded as null; complex numbers as [re, im];
// raw, fixed and variable-length bytes as base64 strings; datetimes as
// integer counts; structs as objects of their fields, converted alike.
func (n *NDArray) MarshalJSON() ([]byte, error) {
	vals, err := n.Values()
	if err != nil {
		return nil, err
	}
	if s, ok := vals.([]string); ok && n.DataType.Kind == KindBytes {
		// Values gives bytes as strings, and a JSON string holds only
		// UTF-8: any other byte would be written as U+FFFD.
		enc := make([]string, len(s))
		for i, e := range s {
			enc[i] = base64.StdEncoding.EncodeToString([]byte(e))
		}
		vals = enc
	}
	data, err := jsonValues(vals)
	if err != nil {
		return nil, err
	}
	shape := n.Shape
	if shape == nil {
		shape = []uint64{}
	}
	return json.Marshal(struct {
		Shape []uint64 `json:"shape"`
		DType string   `json:"dtype"`
		Data  any      `json:"data"`
	}{shape, n.DataType.Name, data})
}

func jsonValues(vals any) (any, error) {
	switch v := vals.(type) {
	case []float32:
		return jsonEach(v), nil
	case []float64:
		return jsonEach(v), nil
	case []complex64:
		return jsonEach(v), nil
	case []complex128:
		return jsonEach(v), nil
	case []map[string]any:
		return jsonEach(v), nil
	case []uint8:
		// Avoid encoding/json's base64 for []byte.
		out := make([]uint16, len(v))
		for i, b := range v {
			out[i] = uint16(b)
		}
		return out, nil
	case [][]byte:
		out := make([]string, len(v))
		for i, b := range v {
			out[i] = base64.StdEncoding.EncodeToString(b)
		}
		return out, nil
	}
	return vals, nil
}

func jsonEach[T any](vals []T) []any {
	out := make([]any, len(vals))
	for i, v := range vals {
		out[i] = jsonValue(v)
	}
	return out
}

// jsonValue converts one element, or one field of a struct element, for
// MarshalJSON: NaN and infinite floats become null, complex numbers
// [re, im], and the fields of structs, nested ones included, are
// converted alike. Other values, []byte fields among them (base64), are
// left to encoding/json.
func jsonValue(v any) any {
	switch x := v.(type) {
	case float32:
		return floatJSON(float64(x))
	case float64:
		return floatJSON(x)
	case complex64:
		return [2]any{floatJSON(float64(real(x))), floatJSON(float64(imag(x)))}
	case complex128:
		return [2]any{floatJSON(real(x)), floatJSON(imag(x))}
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, f := range x {
			out[k] = jsonValue(f)
		}
		return out
	}
	return v
}

func floatJSON(f float64) any {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return nil
	}
	return f
}

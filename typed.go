package zarr

import (
	"context"
	"encoding/binary"
	"fmt"
	"reflect"
	"slices"
	"unsafe"
)

// Element is the set of Go element types ReadInto, ReadSlice and WriteFrom
// take: fixed-width numbers, named types such as "type Celsius float32"
// included.
type Element interface {
	~int8 | ~int16 | ~int32 | ~int64 | ~uint8 | ~uint16 | ~uint32 | ~uint64 |
		~float32 | ~float64 | ~complex64 | ~complex128
}

// littleEndian reports whether the machine stores numbers as NDArray.Data
// does, so that a []T can be read and written as bytes in place. It is a
// variable so that tests can take the other path.
var littleEndian = binary.NativeEndian.Uint16([]byte{1, 0}) == 1

// ReadInto reads the region starting at start with extent count into dst,
// in C (row-major) order. len(dst) must be the number of elements in the
// region, and T the Go type of the array's elements: int8 for "int8",
// float32 for "float32", complex64 for "complex64" and so on, and int64
// counts for numpy.datetime64 and numpy.timedelta64 (NaT is
// math.MinInt64). Read and Convert convert between types. Unlike Read,
// ReadInto allocates no buffer for the region, except on big-endian
// machines: each chunk is copied into dst as it is decoded. If ReadInto
// fails, dst's contents are unspecified.
func ReadInto[T Element](ctx context.Context, a *Array, start, count []uint64, dst []T) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	ds, err := a.typedRegion(reflect.TypeFor[T](), start, count, len(dst))
	if err != nil {
		return err
	}
	return readInto(ctx, a, ds, count, dst)
}

// ReadSlice reads the region starting at start with extent count into a
// new slice of the array's element type, as ReadInto does.
func ReadSlice[T Element](ctx context.Context, a *Array, start, count []uint64) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := a.checkElement(reflect.TypeFor[T]()); err != nil {
		return nil, err
	}
	if _, err := a.regionSelection(start, count); err != nil {
		return nil, err
	}
	if !canAllocate(count, a.meta.DataType) {
		return nil, fmt.Errorf("zarr: selection of shape %v is too large", count)
	}
	n, _ := countElements(count)
	dst := make([]T, n)
	if err := ReadInto(ctx, a, start, count, dst); err != nil {
		return nil, err
	}
	return dst, nil
}

// WriteFrom writes src, in C (row-major) order, to the region starting at
// start with extent count, as Write does. len(src) must be the number of
// elements in the region, and T the Go type of the array's elements (see
// ReadInto). src is not copied first, except on big-endian machines, and
// is not retained.
func WriteFrom[T Element](ctx context.Context, a *Array, start, count []uint64, src []T) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if _, err := a.typedRegion(reflect.TypeFor[T](), start, count, len(src)); err != nil {
		return err
	}
	data := &NDArray{Shape: slices.Clone(count), DataType: a.meta.DataType}
	if littleEndian {
		data.Data = asBytes(src)
	} else {
		// Cannot fail: every Element has a fixed size.
		data.Data, _ = binary.Append(nil, binary.LittleEndian, src)
	}
	return a.Write(ctx, start, data)
}

// typedRegion checks a typed slice of n elements of type t against the
// region starting at start with extent count, and returns the region's
// selection.
func (a *Array) typedRegion(t reflect.Type, start, count []uint64, n int) ([]dimSel, error) {
	if err := a.checkElement(t); err != nil {
		return nil, err
	}
	sel, err := a.regionSelection(start, count)
	if err != nil {
		return nil, err
	}
	if want, ok := countElements(count); !ok || uint64(n) != want {
		return nil, fmt.Errorf("zarr: %d elements for a region of shape %v", n, count)
	}
	return normalizeSelection(sel, a.meta.Shape)
}

// checkElement checks that t is the Go type of the array's elements.
func (a *Array) checkElement(t reflect.Type) error {
	dt := a.meta.DataType
	var ok bool
	switch t.Kind() {
	case reflect.Int8:
		ok = dt.Name == "int8"
	case reflect.Int16:
		ok = dt.Name == "int16"
	case reflect.Int32:
		ok = dt.Name == "int32"
	case reflect.Int64:
		ok = dt.Name == "int64" || dt.Kind == KindDatetime || dt.Kind == KindTimedelta
	case reflect.Uint8:
		ok = dt.Name == "uint8"
	case reflect.Uint16:
		ok = dt.Name == "uint16"
	case reflect.Uint32:
		ok = dt.Name == "uint32"
	case reflect.Uint64:
		ok = dt.Name == "uint64"
	case reflect.Float32:
		ok = dt.Name == "float32"
	case reflect.Float64:
		ok = dt.Name == "float64"
	case reflect.Complex64:
		ok = dt.Name == "complex64"
	case reflect.Complex128:
		ok = dt.Name == "complex128"
	}
	if !ok {
		return fmt.Errorf("zarr: %s elements for an array of %s", t, dt.Name)
	}
	return nil
}

// readInto reads the selection ds, of shape count, into dst.
func readInto[T Element](ctx context.Context, a *Array, ds []dimSel, count []uint64, dst []T) error {
	out := &NDArray{Shape: count, DataType: a.meta.DataType}
	if littleEndian {
		out.Data = asBytes(dst)
	} else {
		out.Data = make([]byte, len(dst)*int(unsafe.Sizeof(*new(T))))
	}
	// dst may hold anything, so missing chunks have to be filled, also with zeros.
	if err := a.readTasks(ctx, orthoTasks(ctx, a.meta.grid, ds), out, stridesOf(count), &a.meta.fill); err != nil {
		return err
	}
	if !littleEndian {
		_, err := binary.Decode(out.Data, binary.LittleEndian, dst)
		return err
	}
	return nil
}

// asBytes returns the memory of s as bytes, which on a little-endian
// machine is the layout of NDArray.Data.
func asBytes[T Element](s []T) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(s)*int(unsafe.Sizeof(*new(T))))
}

// elementsAs returns the memory of the slice s as elements of T, of which each
// element of s holds one or more.
func elementsAs[T byte | float32 | float64](s reflect.Value) []T {
	return unsafe.Slice((*T)(s.UnsafePointer()), s.Len()*int(s.Type().Elem().Size()/unsafe.Sizeof(T(0))))
}

// components returns the real and imaginary parts of s, one after another, in
// its own memory.
func components[F float32 | float64, C complex64 | complex128](s []C) []F {
	return elementsAs[F](reflect.ValueOf(s))
}

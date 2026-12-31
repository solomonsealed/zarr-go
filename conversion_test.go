package zarr

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"testing"
	"time"
)

// float64At converts one element, as Convert and Float64s did with each.
func (n *NDArray) float64At(i int) (float64, error) {
	dt := n.DataType
	b := n.Data[i*dt.Size:]
	switch dt.Kind {
	case KindBool:
		if b[0] != 0 {
			return 1, nil
		}
		return 0, nil
	case KindInt, KindDatetime, KindTimedelta:
		return float64(intAt(b, dt.Size, dt.Bits)), nil
	case KindUint:
		return float64(uintAt(b, dt.Size, dt.Bits)), nil
	case KindFloat:
		return floatAt(dt, b), nil
	}
	return 0, fmt.Errorf("%w: cannot convert %s to float64", ErrUnsupported, dt.Name)
}

// convertSlowly is Convert, one element after another.
func convertSlowly[T Number](n *NDArray) ([]T, error) {
	dt, out := n.DataType, make([]T, n.Len())
	for i := range out {
		switch b := n.Data[i*dt.Size:]; dt.Kind {
		case KindInt, KindDatetime, KindTimedelta:
			out[i] = T(intAt(b, dt.Size, dt.Bits))
		case KindUint:
			out[i] = T(uintAt(b, dt.Size, dt.Bits))
		default:
			f, err := n.float64At(i)
			if err != nil {
				return nil, err
			}
			out[i] = T(f)
		}
	}
	return out, nil
}

// complexSlowly returns complex numbers, one component after another.
func complexSlowly[F float32 | float64](n *NDArray) []F {
	size := n.DataType.componentSize()
	out := make([]F, 2*n.Len())
	for i := range out {
		out[i] = F(floatAt(n.DataType, n.Data[i*size:]))
	}
	return out
}

// numberTypes are the data types whose elements are one or two numbers.
var numberTypes = func() []DataType {
	var out []DataType
	for _, name := range []string{"bool", "int2", "int4", "int8", "int16", "int32", "int64", "uint2", "uint4", "uint8", "uint16", "uint32", "uint64",
		"float32", "float64", "complex64", "complex128"} {
		out = append(out, MustDataType(name))
	}
	for name := range floatFormats {
		out = append(out, MustDataType(name), MustDataType("complex_"+name))
	}
	return append(out, DataType{Name: "numpy.datetime64", Kind: KindDatetime, Size: 8, Unit: "s", ScaleFactor: 1},
		DataType{Name: "numpy.timedelta64", Kind: KindTimedelta, Size: 8, Unit: "s", ScaleFactor: 1})
}()

// randomNumbers fills b with random numbers of the given size. Many are zeros
// or NaNs of both signs, infinities, or limits of the integers.
func randomNumbers(rng *rand.Rand, b []byte, size int) {
	rng.Read(b)
	for ; len(b) >= size; b = b[size:] {
		switch rng.Intn(6) {
		case 0:
			clear(b[:size])
		case 1:
			for k := range size {
				b[k] = 0xff
			}
		case 2: // the exponent of an infinity, a quiet or a signaling NaN
			b[size-1] |= 0x7f
			if size > 1 {
				b[size-2] |= 0xf0
				b[size-2] &^= byte(rng.Intn(2)) << 6 // for float32
				b[size-2] &^= byte(rng.Intn(2)) << 3 // for float64
			}
			if rng.Intn(3) == 0 {
				clear(b[:size-1])
			}
		}
		if rng.Intn(4) == 0 {
			b[size-1] ^= 0x80
		}
	}
}

// sameBits reports whether two slices have the same type and memory.
func sameBits(a, b any) bool {
	x, y := reflect.ValueOf(a), reflect.ValueOf(b)
	return x.Type() == y.Type() && bytes.Equal(elementsAs[byte](x), elementsAs[byte](y))
}

func checkConvert[T Number](t *testing.T, a *NDArray) {
	t.Helper()
	got, err := Convert[T](a)
	want, wantErr := convertSlowly[T](a)
	if fmt.Sprint(err) != fmt.Sprint(wantErr) || !sameBits(got, want) {
		t.Fatalf("Convert[%T] of %d elements of %s: %v, %v\nwant %v, %v", *new(T), a.Len(), a.DataType.Name, got, err, want, wantErr)
	}
}

// Convert, Float64s and Values give the bits that converting one element after
// another gives, also those of NaNs and of numbers that T does not hold.
func TestConvertNumbers(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, dt := range numberTypes {
		for _, n := range []int{0, 1, 2, 5000} {
			a := &NDArray{Shape: []uint64{uint64(n)}, DataType: dt, Data: make([]byte, n*dt.Size)}
			randomNumbers(rng, a.Data, dt.componentSize())
			checkConvert[int8](t, a)
			checkConvert[int16](t, a)
			checkConvert[int32](t, a)
			checkConvert[int64](t, a)
			checkConvert[int](t, a)
			checkConvert[uint8](t, a)
			checkConvert[uint16](t, a)
			checkConvert[uint32](t, a)
			checkConvert[uint64](t, a)
			checkConvert[uint](t, a)
			checkConvert[float32](t, a)
			checkConvert[float64](t, a)
			checkConvert[celsius](t, a)
			got, err := a.Float64s()
			if want, wantErr := convertSlowly[float64](a); fmt.Sprint(err) != fmt.Sprint(wantErr) || !sameBits(got, want) {
				t.Fatalf("Float64s of %d elements of %s: %v, %v\nwant %v, %v", n, dt.Name, got, err, want, wantErr)
			}

			vals, err := a.Values()
			must(t, err)
			var want any
			switch signed := dt.Kind == KindInt || dt.Kind == KindDatetime || dt.Kind == KindTimedelta; {
			case dt.Kind == KindBool:
				v := make([]bool, n)
				for i := range v {
					v[i] = a.Data[i] != 0
				}
				want = v
			case signed && dt.Size == 1:
				want, _ = convertSlowly[int8](a)
			case signed && dt.Size == 2:
				want, _ = convertSlowly[int16](a)
			case signed && dt.Size == 4:
				want, _ = convertSlowly[int32](a)
			case signed:
				want, _ = convertSlowly[int64](a)
			case dt.Kind == KindUint && dt.Size == 1:
				want, _ = convertSlowly[uint8](a)
			case dt.Kind == KindUint && dt.Size == 2:
				want, _ = convertSlowly[uint16](a)
			case dt.Kind == KindUint && dt.Size == 4:
				want, _ = convertSlowly[uint32](a)
			case dt.Kind == KindUint:
				want, _ = convertSlowly[uint64](a)
			case dt.Name == "float64":
				want, _ = convertSlowly[float64](a)
			case dt.Kind == KindFloat:
				want, _ = convertSlowly[float32](a)
			case dt.Name == "complex128":
				vals, want = components[float64](vals.([]complex128)), complexSlowly[float64](a)
			default:
				vals, want = components[float32](vals.([]complex64)), complexSlowly[float32](a)
			}
			if !sameBits(vals, want) {
				t.Fatalf("Values of %d elements of %s: %v\nwant %v", n, dt.Name, vals, want)
			}
		}
	}
}

// FromValues stores the bytes, or returns the error, that setElement gives for
// one element after another.
func TestFromNumbers(t *testing.T) {
	withByteOrder(t, func(t *testing.T) {
		rng := rand.New(rand.NewSource(2))
		for _, typ := range []reflect.Type{reflect.TypeFor[bool](), reflect.TypeFor[int8](), reflect.TypeFor[int16](), reflect.TypeFor[int32](),
			reflect.TypeFor[int64](), reflect.TypeFor[int](), reflect.TypeFor[uint8](), reflect.TypeFor[uint16](), reflect.TypeFor[uint32](),
			reflect.TypeFor[uint64](), reflect.TypeFor[uint](), reflect.TypeFor[uintptr](), reflect.TypeFor[float32](), reflect.TypeFor[float64](),
			reflect.TypeFor[complex64](), reflect.TypeFor[complex128](), reflect.TypeFor[celsius](), reflect.TypeFor[time.Duration]()} {
			for _, n := range []int{0, 1, 2, 500} {
				vals := reflect.MakeSlice(reflect.SliceOf(typ), n, n)
				mem := elementsAs[byte](vals)
				switch typ.Kind() {
				case reflect.Bool:
					for i := range mem {
						mem[i] = byte(rng.Intn(2))
					}
				case reflect.Complex64, reflect.Complex128:
					randomNumbers(rng, mem, int(typ.Size()/2))
				default:
					randomNumbers(rng, mem, int(typ.Size()))
				}
				for _, dt := range numberTypes {
					want, wantErr := make([]byte, n*dt.Size), error(nil)
					for i := 0; i < n && wantErr == nil; i++ {
						if err := setElement(want[i*dt.Size:(i+1)*dt.Size], dt, vals.Index(i)); err != nil {
							wantErr = fmt.Errorf("zarr: element %d: %w", i, err)
						}
					}
					got, err := FromValues([]uint64{uint64(n)}, dt, vals.Interface())
					if fmt.Sprint(err) != fmt.Sprint(wantErr) {
						t.Fatalf("%d elements of %s as %s: %v, want %v", n, typ, dt.Name, err, wantErr)
					}
					if err == nil && !bytes.Equal(got.Data, want) {
						t.Fatalf("%v as %s: % x\nwant % x", vals, dt.Name, got.Data, want)
					}
				}
			}
		}
	})
}

// Every number of the narrow formats is the one that math.Ldexp gives.
func TestNarrowFloats(t *testing.T) {
	for name, f := range floatFormats {
		for b := range uint64(1) << f.bits {
			got := f.decode(b)
			if math.IsNaN(got) || math.IsInf(got, 0) {
				continue
			}
			exp, mant := int(b>>f.mantBits&f.expMax()), b&f.mantMax()
			if exp > 0 || f.kind == nanE8M0 {
				mant |= 1 << f.mantBits
			} else {
				exp = 1
			}
			want := math.Ldexp(float64(mant), exp-f.bias-f.mantBits)
			if b&f.signBit() != 0 {
				want = -want
			}
			if math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("%s %#x: %v, want %v", name, b, got, want)
			}
		}
	}
}

// No element costs an allocation. Counts of datetimes cost five each.
func TestConversionAllocations(t *testing.T) {
	const n = 10_000
	counts := make([]int64, n)
	for _, dt := range numberTypes {
		a := &NDArray{Shape: []uint64{n}, DataType: dt, Data: make([]byte, n*dt.Size)}
		if got := testing.AllocsPerRun(5, func() {
			a.Values()
			a.Float64s()
			FromValues(a.Shape, dt, counts)
		}); got > 100 {
			t.Errorf("%s: %v allocations for %d elements", dt.Name, got, n)
		}
	}
}

func BenchmarkConversions(b *testing.B) {
	const n = 1 << 20
	shape := []uint64{n}
	f32, f64, i32, c64 := make([]float32, n), make([]float64, n), make([]int32, n), make([]complex64, n)
	for i := range f32 {
		f32[i], f64[i], i32[i], c64[i] = float32(math.Sin(float64(i))), math.Sin(float64(i)), int32(i), complex(float32(i), 1)
	}
	array := func(name string, vals any) *NDArray {
		a, err := FromValues(shape, MustDataType(name), vals)
		if err != nil {
			b.Fatal(err)
		}
		return a
	}
	af32, af64, ai32, ac64, af16 := array("float32", f32), array("float64", f64), array("int32", i32), array("complex64", c64), array("float16", f32)
	for _, c := range []struct {
		name string
		f    func() (any, error)
	}{
		{"Values/int32", ai32.Values}, {"Values/float32", af32.Values}, {"Values/float64", af64.Values},
		{"Values/complex64", ac64.Values}, {"Values/float16", af16.Values},
		{"Convert/int32", func() (any, error) { return Convert[int32](ai32) }},
		{"Convert/float32", func() (any, error) { return Convert[float32](af32) }},
		{"Convert/float32 to float64", func() (any, error) { return Convert[float64](af32) }},
		{"FromSlice/int32", func() (any, error) { return FromSlice(shape, i32) }},
		{"FromSlice/float32", func() (any, error) { return FromSlice(shape, f32) }},
		{"FromSlice/float64", func() (any, error) { return FromSlice(shape, f64) }},
		{"FromSlice/complex64", func() (any, error) { return FromSlice(shape, c64) }},
		{"FromValues/float64 as float32", func() (any, error) { return FromValues(shape, af32.DataType, f64) }},
	} {
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := c.f(); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/element")
		})
	}
}

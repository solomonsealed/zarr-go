package zarr

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
)

// withByteOrder runs f with ReadInto and WriteFrom using memory in place
// (as on little-endian machines) and copying (as on big-endian ones).
func withByteOrder(t *testing.T, f func(t *testing.T)) {
	for _, little := range []bool{true, false} {
		t.Run(map[bool]string{true: "in place", false: "copying"}[little], func(t *testing.T) {
			saved := littleEndian
			littleEndian = little
			defer func() { littleEndian = saved }()
			f(t)
		})
	}
}

// checkTyped writes a region with WriteFrom and with Write, compares the
// stores, and reads regions back with ReadInto and ReadSlice, comparing
// them with Read.
func checkTyped[T Element](t *testing.T, spec ArraySpec, gen func(i int) T) {
	ctx := context.Background()
	layouts := map[string]func(ArraySpec) ArraySpec{
		"regular": func(s ArraySpec) ArraySpec { return s },
		"edge chunks": func(s ArraySpec) ArraySpec {
			s.ChunkShape = []uint64{2, 4}
			return s
		},
	}
	if spec.ZarrFormat != 2 {
		layouts["sharded"] = func(s ArraySpec) ArraySpec {
			s.ChunkShape, s.ShardShape = []uint64{1, 3}, []uint64{3, 6}
			return s
		}
		layouts["rectilinear"] = func(s ArraySpec) ArraySpec {
			s.ChunkEdges = [][]uint64{{1, 4, 2}, nil}
			return s
		}
	}
	for _, name := range slices.Sorted(maps.Keys(layouts)) {
		t.Run(name, func(t *testing.T) {
			s := layouts[name](spec)
			s.Shape = []uint64{7, 9}
			if s.ChunkShape == nil {
				s.ChunkShape = []uint64{3, 3}
			}
			typed, plain := NewMemoryStore(), NewMemoryStore()
			a, err := CreateArray(ctx, typed, "a", s, nil)
			must(t, err)
			b, err := CreateArray(ctx, plain, "a", s, nil)
			must(t, err)

			start, count := []uint64{1, 2}, []uint64{5, 6}
			src := make([]T, 30)
			for i := range src {
				src[i] = gen(i)
			}
			must(t, WriteFrom(ctx, a, start, count, src))
			data, err := FromValues(count, b.DataType(), src)
			must(t, err)
			must(t, b.Write(ctx, start, data))
			if !maps.EqualFunc(typed.data, plain.data, bytes.Equal) {
				t.Fatalf("WriteFrom stored %v, Write %v", slices.Sorted(maps.Keys(typed.data)), slices.Sorted(maps.Keys(plain.data)))
			}
			// src is not retained.
			src[0] = gen(99)
			if got, err := ReadSlice[T](ctx, a, start, count); err != nil || got[0] != gen(0) {
				t.Fatalf("after changing src: %v, %v", got, err)
			}

			for _, r := range []struct{ start, count []uint64 }{
				{[]uint64{0, 0}, []uint64{7, 9}}, // with unwritten elements
				{start, count},
				{[]uint64{2, 5}, []uint64{3, 1}},
				{[]uint64{6, 8}, []uint64{1, 1}},
				{[]uint64{3, 3}, []uint64{0, 4}},
			} {
				want, err := a.Read(ctx, r.start, r.count)
				must(t, err)
				n := len(want.Data) / want.DataType.Size
				dst := make([]T, n)
				for i := range dst {
					dst[i] = gen(1000 + i) // overwritten, also by fill values
				}
				must(t, ReadInto(ctx, a, r.start, r.count, dst))
				if got, _ := binary.Append(nil, binary.LittleEndian, dst); !bytes.Equal(got, want.Data) {
					t.Errorf("ReadInto %v %v: %v, Read %v", r.start, r.count, dst, want.Data)
				}
				got, err := ReadSlice[T](ctx, a, r.start, r.count)
				must(t, err)
				if g, _ := binary.Append(nil, binary.LittleEndian, got); !bytes.Equal(g, want.Data) {
					t.Errorf("ReadSlice %v %v: %v, ReadInto %v", r.start, r.count, got, dst)
				}
			}
		})
	}
}

func TestTypedSlices(t *testing.T) {
	datetime, err := ParseDataTypeJSON([]byte(`{"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}}`))
	must(t, err)
	timedelta, err := ParseDataTypeJSON([]byte(`{"name": "numpy.timedelta64", "configuration": {"unit": "ms", "scale_factor": 10}}`))
	must(t, err)
	for _, format := range []int{3, 2} {
		v := func(v3, v2 string) ArraySpec {
			if format == 2 {
				return ArraySpec{ZarrFormat: 2, DataType: v2}
			}
			return ArraySpec{DataType: v3}
		}
		withFill := func(s ArraySpec, fill any) ArraySpec { s.FillValue = fill; return s }
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			withByteOrder(t, func(t *testing.T) {
				t.Run("int8", func(t *testing.T) { checkTyped(t, v("int8", "|i1"), func(i int) int8 { return int8(i - 64) }) })
				t.Run("int16", func(t *testing.T) {
					checkTyped(t, withFill(v("int16", ">i2"), -2), func(i int) int16 { return int16(i * -1031) })
				})
				t.Run("int32", func(t *testing.T) { checkTyped(t, v("int32", "<i4"), func(i int) int32 { return int32(i) * -70001 }) })
				t.Run("int64", func(t *testing.T) {
					checkTyped(t, v("int64", ">i8"), func(i int) int64 { return math.MinInt64 + int64(i)*(1<<55+3) })
				})
				t.Run("uint8", func(t *testing.T) { checkTyped(t, v("uint8", "|u1"), func(i int) uint8 { return uint8(i * 9) }) })
				t.Run("uint16", func(t *testing.T) { checkTyped(t, v("uint16", ">u2"), func(i int) uint16 { return uint16(i * 2099) }) })
				t.Run("uint32", func(t *testing.T) {
					checkTyped(t, withFill(v("uint32", "<u4"), 7), func(i int) uint32 { return uint32(i) * 143000001 })
				})
				t.Run("uint64", func(t *testing.T) {
					checkTyped(t, v("uint64", ">u8"), func(i int) uint64 { return math.MaxUint64 - uint64(i)*(1<<57+1) })
				})
				t.Run("float32", func(t *testing.T) {
					checkTyped(t, withFill(v("float32", ">f4"), "NaN"), func(i int) float32 { return float32(i) / 3 })
				})
				t.Run("float64", func(t *testing.T) {
					checkTyped(t, withFill(v("float64", "<f8"), -1.5), func(i int) float64 { return math.Ldexp(float64(i)/7, i*30-500) })
				})
				t.Run("complex64", func(t *testing.T) {
					checkTyped(t, v("complex64", ">c8"), func(i int) complex64 { return complex(float32(i)/3, -float32(i)) })
				})
				t.Run("complex128", func(t *testing.T) {
					checkTyped(t, v("complex128", "<c16"), func(i int) complex128 { return complex(float64(i)/7, math.Inf(1-i%3)) })
				})
				t.Run("named", func(t *testing.T) {
					checkTyped(t, v("float32", "<f4"), func(i int) celsius { return celsius(i) - 273.15 })
				})
				// Datetime counts, NaT (MinInt64) included.
				dt, td := ArraySpec{ZarrFormat: format, Type: datetime}, ArraySpec{ZarrFormat: format, Type: timedelta}
				if format == 2 {
					dt, td = v("", ">M8[s]"), v("", "<m8[10ms]")
				}
				t.Run("datetime", func(t *testing.T) {
					checkTyped(t, dt, func(i int) int64 { return []int64{math.MinInt64, 1 << 40, -86400}[i%3] * int64(1+i%3) })
				})
				t.Run("timedelta", func(t *testing.T) { checkTyped(t, td, func(i int) int64 { return int64(i-15) * 1_000_003 }) })
			})
		})
	}
}

// Zero-dimensional arrays hold one element; empty regions none.
func TestTypedSlicesShapes(t *testing.T) {
	ctx := context.Background()
	withByteOrder(t, func(t *testing.T) {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{}, DataType: "float64", FillValue: 2.5}, nil)
		must(t, err)
		if got, err := ReadSlice[float64](ctx, a, nil, nil); err != nil || !slices.Equal(got, []float64{2.5}) {
			t.Errorf("0-d fill: %v, %v", got, err)
		}
		must(t, WriteFrom(ctx, a, []uint64{}, []uint64{}, []float64{-1}))
		dst := []float64{0}
		if err := ReadInto(ctx, a, []uint64{}, []uint64{}, dst); err != nil || dst[0] != -1 {
			t.Errorf("0-d: %v, %v", dst, err)
		}

		e, err := CreateArray(ctx, NewMemoryStore(), "e", ArraySpec{Shape: []uint64{0, 3}, DataType: "uint16"}, nil)
		must(t, err)
		must(t, WriteFrom(ctx, e, []uint64{0, 0}, []uint64{0, 3}, []uint16{}))
		must(t, ReadInto(ctx, e, []uint64{0, 1}, []uint64{0, 2}, []uint16(nil)))
		if got, err := ReadSlice[uint16](ctx, e, []uint64{0, 0}, []uint64{0, 3}); err != nil || got == nil || len(got) != 0 {
			t.Errorf("empty: %#v, %v", got, err)
		}
	})
}

// TestTypedSliceErrors checks that refused calls report why and leave the
// store and dst unchanged.
func TestTypedSliceErrors(t *testing.T) {
	ctx := context.Background()
	done, cancel := context.WithCancel(ctx)
	cancel()
	s := NewMemoryStore()
	create := func(name string, spec ArraySpec) *Array {
		a, err := CreateArray(ctx, s, name, spec, nil)
		must(t, err)
		return a
	}
	f32 := create("f32", ArraySpec{Shape: []uint64{4, 5}, ChunkShape: []uint64{2, 2}, DataType: "float32"})
	must(t, WriteFrom(ctx, f32, []uint64{0, 0}, []uint64{4, 5}, make([]float32, 20)))
	u64 := create("u64", ArraySpec{Shape: []uint64{3}, DataType: "uint64"})
	i4 := create("i4", ArraySpec{Shape: []uint64{3}, DataType: "int4"})
	f16 := create("f16", ArraySpec{Shape: []uint64{3}, DataType: "float16"})
	str := create("str", ArraySpec{Shape: []uint64{3}, DataType: "string"})
	b := create("bool", ArraySpec{Shape: []uint64{3}, DataType: "bool"})
	// 2^64 bytes (see TestCanceledContext).
	huge := create("huge", ArraySpec{Shape: []uint64{1 << 62}, ChunkShape: []uint64{1 << 20}, DataType: "int32"})
	bad := create("bad", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "float32"})
	must(t, WriteFrom(ctx, bad, []uint64{0}, []uint64{4}, []float32{1, 2, 3, 4}))
	s.data["bad/c/1"] = []byte("not zstd")
	before := maps.Clone(s.data)

	dst := []float32{1, 2, 3, 4, 5, 6}
	whole := []uint64{4, 5}
	for _, c := range []struct {
		name string
		op   func() error
		want string
	}{
		{"ReadInto/float64", func() error { return ReadInto(ctx, f32, []uint64{0, 0}, []uint64{2, 3}, make([]float64, 6)) }, "float64 elements for an array of float32"},
		{"ReadSlice/int64", func() error { _, err := ReadSlice[int64](ctx, u64, []uint64{0}, []uint64{3}); return err }, "int64 elements for an array of uint64"},
		{"WriteFrom/int8", func() error { return WriteFrom(ctx, i4, []uint64{0}, []uint64{3}, []int8{1, 2, 3}) }, "int8 elements for an array of int4"},
		{"ReadInto/uint16", func() error { return ReadInto(ctx, f16, []uint64{0}, []uint64{3}, make([]uint16, 3)) }, "uint16 elements for an array of float16"},
		{"ReadSlice/string", func() error { _, err := ReadSlice[uint8](ctx, str, []uint64{0}, []uint64{3}); return err }, "uint8 elements for an array of string"},
		{"WriteFrom/bool", func() error { return WriteFrom(ctx, b, []uint64{0}, []uint64{3}, []uint8{1, 0, 1}) }, "uint8 elements for an array of bool"},
		{"ReadInto/short", func() error { return ReadInto(ctx, f32, []uint64{0, 0}, []uint64{2, 4}, dst) }, "6 elements for a region of shape [2 4]"},
		{"ReadInto/long", func() error { return ReadInto(ctx, f32, []uint64{0, 0}, []uint64{1, 5}, dst) }, "6 elements for a region of shape [1 5]"},
		{"WriteFrom/short", func() error { return WriteFrom(ctx, f32, []uint64{0, 0}, whole, dst) }, "6 elements for a region of shape [4 5]"},
		{"ReadInto/bounds", func() error { return ReadInto(ctx, f32, []uint64{3, 0}, []uint64{2, 3}, dst) }, "out of bounds"},
		{"ReadSlice/bounds", func() error { _, err := ReadSlice[float32](ctx, f32, []uint64{0, 5}, []uint64{1, 1}); return err }, "out of bounds"},
		{"WriteFrom/bounds", func() error { return WriteFrom(ctx, f32, []uint64{0, 4}, []uint64{3, 2}, dst) }, "out of bounds"},
		{"ReadInto/dimensions", func() error { return ReadInto(ctx, f32, []uint64{0}, []uint64{6}, dst) }, "region has 1/1 dimensions, array has 2"},
		{"ReadSlice/huge", func() error { _, err := ReadSlice[int32](ctx, huge, []uint64{0}, []uint64{1 << 62}); return err }, "too large"},
		{"ReadInto/huge", func() error { return ReadInto(ctx, huge, []uint64{0}, []uint64{1 << 62}, make([]int32, 4)) }, "4 elements for a region of shape [4611686018427387904]"},
		{"ReadInto/corrupt", func() error { return ReadInto(ctx, bad, []uint64{1}, []uint64{3}, make([]float32, 3)) }, "decoding chunk [1]"},
		{"ReadSlice/corrupt", func() error { _, err := ReadSlice[float32](ctx, bad, []uint64{0}, []uint64{4}); return err }, "decoding chunk [1]"},
		{"ReadInto/canceled", func() error { return ReadInto(done, f32, []uint64{0, 0}, []uint64{2, 3}, dst) }, "context canceled"},
		{"ReadSlice/canceled", func() error { _, err := ReadSlice[float32](done, f32, []uint64{0, 0}, whole); return err }, "context canceled"},
		{"WriteFrom/canceled", func() error { return WriteFrom(done, f32, []uint64{0, 0}, []uint64{2, 3}, dst) }, "context canceled"},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := c.op()
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("got %v, want %q", err, c.want)
			}
			if strings.HasSuffix(c.name, "canceled") && !errors.Is(err, context.Canceled) {
				t.Errorf("%v is not context.Canceled", err)
			}
		})
	}
	if !maps.EqualFunc(s.data, before, bytes.Equal) {
		t.Errorf("store changed: %v", slices.Sorted(maps.Keys(s.data)))
	}
	if !slices.Equal(dst, []float32{1, 2, 3, 4, 5, 6}) {
		t.Errorf("dst changed: %v", dst)
	}
}

// TestTypedSlicesAllocate checks that ReadInto and WriteFrom allocate no
// buffer for the region, which Read and Write with FromSlice do.
func TestTypedSlicesAllocate(t *testing.T) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{512, 512}, ChunkShape: []uint64{128, 128}, DataType: "float32", Compressors: []CodecSpec{}}, nil)
	must(t, err)
	start, count := []uint64{0, 0}, []uint64{512, 512}
	vals := make([]float32, 512*512)
	for i := range vals {
		vals[i] = float32(i)
	}
	region := uint64(len(vals) * 4)
	data, err := FromSlice(count, vals)
	must(t, err)
	write := allocated(func() { must(t, a.Write(ctx, start, data)) })
	writeFrom := allocated(func() { must(t, WriteFrom(ctx, a, start, count, vals)) })
	fromSliceWrite := allocated(func() {
		d, err := FromSlice(count, vals)
		must(t, err)
		must(t, a.Write(ctx, start, d))
	})
	dst := make([]float32, len(vals))
	read := allocated(func() { _, err := a.Read(ctx, start, count); must(t, err) })
	readInto := allocated(func() { must(t, ReadInto(ctx, a, start, count, dst)) })
	t.Logf("region %d bytes; Write %d, WriteFrom %d, FromSlice+Write %d; Read %d, ReadInto %d", region, write, writeFrom, fromSliceWrite, read, readInto)
	if !slices.Equal(dst, vals) {
		t.Fatal("ReadInto returned other values")
	}
	if writeFrom > write+region/8 || fromSliceWrite < writeFrom+region*7/8 {
		t.Errorf("WriteFrom allocated %d bytes, Write %d, FromSlice+Write %d (region %d)", writeFrom, write, fromSliceWrite, region)
	}
	if read < readInto+region*7/8 {
		t.Errorf("ReadInto allocated %d bytes, Read %d (region %d)", readInto, read, region)
	}
}

func BenchmarkTypedSlices(b *testing.B) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{1024, 1024}, ChunkShape: []uint64{256, 256}, DataType: "float32", Compressors: []CodecSpec{}}, nil)
	if err != nil {
		b.Fatal(err)
	}
	start, count := []uint64{0, 0}, []uint64{1024, 1024}
	vals := make([]float32, 1024*1024)
	for i := range vals {
		vals[i] = float32(i)
	}
	b.Run("FromSlice+Write", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			d, _ := FromSlice(count, vals)
			if err := a.Write(ctx, start, d); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("WriteFrom", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if err := WriteFrom(ctx, a, start, count, vals); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Read", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := a.Read(ctx, start, count); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Read+Convert", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			n, err := a.Read(ctx, start, count)
			if err != nil {
				b.Fatal(err)
			}
			if _, err := Convert[float32](n); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ReadSlice", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := ReadSlice[float32](ctx, a, start, count); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ReadInto", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if err := ReadInto(ctx, a, start, count, vals); err != nil {
				b.Fatal(err)
			}
		}
	})
}

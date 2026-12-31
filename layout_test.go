package zarr

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
)

// transposeSlowly is NumPy's a.transpose(p), one element after another. It
// returns the positions of the elements in a.
func transposeSlowly(shape []uint64, p []int) []uint64 {
	out := make([]uint64, len(p))
	for i, o := range p {
		out[i] = shape[o]
	}
	strides := stridesOf(shape)
	var positions []uint64
	forEachIndex(out, func(_ uint64, c []uint64) bool {
		var at uint64
		for d, x := range c {
			at += x * strides[p[d]]
		}
		positions = append(positions, at)
		return true
	})
	return positions
}

// Transposing a chunk moves every element to its place, for any shape, order
// and size of element, and leaves the chunk alone.
func TestPermute(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	types := []DataType{MustDataType("string")}
	for _, name := range []string{"uint8", "int16", "r24", "float32", "float64", "r72", "complex128", "r136"} {
		types = append(types, MustDataType(name))
	}
	check := func(shape []uint64, p []int) {
		t.Helper()
		positions := transposeSlowly(shape, p)
		for _, dt := range types {
			a := &NDArray{Shape: shape, DataType: dt}
			var want NDArray
			if dt.Variable() {
				a.Strings = make([]string, len(positions))
				for i := range a.Strings {
					a.Strings[i] = fmt.Sprint(i)
				}
				for _, i := range positions {
					want.Strings = append(want.Strings, a.Strings[i])
				}
			} else {
				a.Data = make([]byte, len(positions)*dt.Size)
				rng.Read(a.Data)
				for _, i := range positions {
					want.Data = append(want.Data, a.Data[int(i)*dt.Size:][:dt.Size]...)
				}
			}
			before := a.Clone()
			got := permute(a, p)
			for i, o := range p {
				if got.Shape[i] != shape[o] {
					t.Fatalf("%v by %v has the shape %v", shape, p, got.Shape)
				}
			}
			if !bytes.Equal(got.Data, want.Data) || !slices.Equal(got.Strings, want.Strings) {
				t.Fatalf("%v of %s by %v is wrong", shape, dt.Name, p)
			}
			if !bytes.Equal(a.Data, before.Data) || !slices.Equal(a.Strings, before.Strings) {
				t.Fatalf("%v of %s by %v: the source has changed", shape, dt.Name, p)
			}
		}
	}
	for range 500 {
		nd := rng.Intn(7)
		shape := make([]uint64, nd)
		for d := range shape {
			shape[d] = uint64(1 + rng.Intn([]int{0, 200, 60, 15, 8, 5, 4}[nd]))
			switch rng.Intn(16) {
			case 0, 1, 2:
				shape[d] = 1
			case 3:
				shape[d] = 0
			}
		}
		check(shape, rng.Perm(nd))
	}
	// Chunks that are transposed in several blocks.
	check([]uint64{300, 201}, []int{1, 0})
	check([]uint64{3, 70, 90}, []int{1, 2, 0})
	check([]uint64{70, 90, 3}, []int{2, 0, 1})
	check([]uint64{2, 70, 90, 3}, []int{3, 2, 1, 0})
	check([]uint64{19, 23, 29, 2}, []int{2, 0, 3, 1})
}

// The byte order of every number changes, and nothing else.
func TestSwapInPlace(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	field := func(name string, dt DataType, offset int) StructField {
		return StructField{Name: name, Type: dt, Offset: offset}
	}
	structOf := func(size int, fields ...StructField) DataType {
		return DataType{Name: "struct", Kind: KindStruct, Size: size, Fields: fields}
	}
	f4, i2, u1 := MustDataType("float32"), MustDataType("int16"), MustDataType("uint8")
	pair := structOf(8, field("x", f4, 0), field("y", f4, 4))
	types := []DataType{pair, structOf(7, field("a", u1, 0), field("b", f4, 1), field("c", i2, 5)), structOf(10, field("p", pair, 0), field("q", i2, 8)),
		structOf(2, field("a", u1, 0), field("b", u1, 1)), {Name: "fixed_length_utf32", Kind: KindFixedString, Size: 12}}
	for _, name := range []string{"bool", "int4", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64", "float16", "bfloat16", "float8_e5m2",
		"float32", "float64", "complex64", "complex128", "complex_float16", "r24"} {
		types = append(types, MustDataType(name))
	}
	for _, dt := range types {
		for _, n := range []int{0, 1, 2, 3, 5, 8, 100, 101, 102, 103} {
			data := make([]byte, n*dt.Size+rng.Intn(dt.Size)) // the last element may be incomplete
			rng.Read(data)
			want := slices.Clone(data)
			for e := range n {
				for _, u := range dt.swapUnits() {
					slices.Reverse(want[e*dt.Size+u[0]:][:u[1]])
				}
			}
			if swapped := byteSwap(dt, data); !bytes.Equal(swapped, want) {
				t.Errorf("%d elements of %s %v: % x, want % x", n, dt.Name, dt.Fields, swapped, want)
			}
			if swapInPlace(dt, data); !bytes.Equal(data, want) {
				t.Errorf("%d elements of %s %v in place: % x, want % x", n, dt.Name, dt.Fields, data, want)
			}
		}
	}
}

// BenchmarkLayouts reads and writes 16 MiB of heights in chunks of 1 MiB.
func BenchmarkLayouts(b *testing.B) {
	ctx := context.Background()
	const side = 2048
	whole := []uint64{side, side}
	rng := rand.New(rand.NewSource(1))
	vals := make([]float32, side*side)
	for i := range vals {
		x, y := float64(i%side)/side, float64(i/side)/side
		vals[i] = float32(math.Round(10*(850+120*math.Sin(9*x)*math.Cos(7*y)+rng.NormFloat64()/5)) / 10)
	}
	zstd := []CodecSpec{CodecJSON("zstd", `{"id":"zstd","level":0,"checksum":false}`)}
	for _, c := range []struct {
		name, order, dtype string
		compressors        []CodecSpec
	}{
		{"zstd/C/little", "C", "<f4", zstd}, {"zstd/F/little", "F", "<f4", zstd}, {"zstd/C/big", "C", ">f4", zstd}, {"zstd/F/big", "F", ">f4", zstd},
		{"raw/C/little", "C", "<f4", []CodecSpec{}}, {"raw/F/little", "F", "<f4", []CodecSpec{}}, {"raw/C/big", "C", ">f4", []CodecSpec{}},
	} {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{ZarrFormat: 2, Order: c.order, Shape: whole, ChunkShape: []uint64{512, 512}, DataType: c.dtype, Compressors: c.compressors}, nil)
		if err != nil {
			b.Fatal(err)
		}
		if err := WriteFrom(ctx, a, []uint64{0, 0}, whole, vals); err != nil {
			b.Fatal(err)
		}
		b.Run(c.name+"/read", func(b *testing.B) {
			b.SetBytes(4 * side * side)
			dst := make([]float32, side*side)
			for b.Loop() {
				if err := ReadInto(ctx, a, []uint64{0, 0}, whole, dst); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/write", func(b *testing.B) {
			b.SetBytes(4 * side * side)
			for b.Loop() {
				if err := WriteFrom(ctx, a, []uint64{0, 0}, whole, vals); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

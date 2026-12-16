package zarr

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
)

func TestArrayRead(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	a, err := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{4, 5}, ChunkShape: []uint64{3, 2}, DataType: "int32"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vals := make([]int32, 20)
	for i := range vals {
		vals[i] = int32(i)
	}
	data, _ := FromSlice([]uint64{4, 5}, vals)
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		start, count []uint64
		want         []int32
	}{
		{[]uint64{1, 2}, []uint64{2, 3}, []int32{7, 8, 9, 12, 13, 14}},
		{[]uint64{0, 0}, []uint64{4, 5}, vals},
		{[]uint64{3, 4}, []uint64{1, 1}, []int32{19}},
		{[]uint64{2, 1}, []uint64{0, 3}, []int32{}},
	} {
		got, err := a.Read(ctx, tc.start, tc.count)
		if err != nil {
			t.Errorf("Read(%v, %v): %v", tc.start, tc.count, err)
			continue
		}
		v, _ := got.Values()
		if !slices.Equal(got.Shape, tc.count) || !slices.Equal(v.([]int32), tc.want) {
			t.Errorf("Read(%v, %v) = %v %v", tc.start, tc.count, got.Shape, v)
		}
	}
	for _, tc := range []struct{ start, count []uint64 }{
		{[]uint64{0}, []uint64{1}},
		{[]uint64{0, 0}, []uint64{1}},
		{[]uint64{3, 0}, []uint64{2, 1}},
		{[]uint64{0, 5}, []uint64{1, 1}},
		{[]uint64{1, 0}, []uint64{math.MaxUint64, 1}}, // start+count wraps
	} {
		if _, err := a.Read(ctx, tc.start, tc.count); err == nil {
			t.Errorf("Read(%v, %v) accepted", tc.start, tc.count)
		}
	}
}

func TestDimensionNames(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	for _, tc := range []struct {
		spec ArraySpec
		want []string
	}{
		{ArraySpec{Shape: []uint64{2, 3}, DataType: "int8", DimensionNames: []string{"y", ""}}, []string{"y", ""}},
		{ArraySpec{Shape: []uint64{2, 3}, DataType: "int8"}, []string{"", ""}},
		{ArraySpec{ZarrFormat: 2, Shape: []uint64{2, 3}, DataType: "|i1"}, []string{"", ""}},
		{ArraySpec{Shape: []uint64{}, DataType: "int8"}, []string{}},
	} {
		a, err := CreateArray(ctx, st, "a", tc.spec, &CreateOptions{Overwrite: true})
		if err != nil {
			t.Fatal(err)
		}
		// Through the stored document, too.
		b, err := OpenArray(ctx, st, "a", nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, arr := range []*Array{a, b} {
			if got := arr.DimensionNames(); !slices.Equal(got, tc.want) {
				t.Errorf("%v: DimensionNames = %q, want %q", tc.spec.DimensionNames, got, tc.want)
			}
		}
	}
	if _, err := CreateArray(ctx, st, "b", ArraySpec{Shape: []uint64{2}, DataType: "int8", DimensionNames: []string{"x", "y"}}, nil); err == nil {
		t.Error("two names for one dimension accepted")
	}
}

func TestNDArrayCloneReshape(t *testing.T) {
	n, _ := FromSlice([]uint64{2, 3}, []int16{1, 2, 3, 4, 5, 6})
	c := n.Clone()
	c.Data[0], c.Shape[0] = 9, 6
	if n.Data[0] != 1 || n.Shape[0] != 2 {
		t.Errorf("Clone shares memory: %v %v", n.Shape, n.Data)
	}
	s, _ := FromStrings([]uint64{2}, []string{"a", "b"})
	cs := s.Clone()
	cs.Strings[0] = "z"
	if s.Strings[0] != "a" || cs.DataType.Name != "string" {
		t.Errorf("Clone of strings: %v %v", s.Strings, cs.DataType.Name)
	}

	shape := []uint64{3, 2}
	r, err := n.Reshape(shape)
	if err != nil {
		t.Fatal(err)
	}
	shape[0] = 7
	if !slices.Equal(r.Shape, []uint64{3, 2}) || !slices.Equal(n.Shape, []uint64{2, 3}) {
		t.Errorf("shapes: reshaped %v, original %v", r.Shape, n.Shape)
	}
	if v, _ := r.Values(); !slices.Equal(v.([]int16), []int16{1, 2, 3, 4, 5, 6}) {
		t.Errorf("reshaped values = %v", v)
	}
	r.Data[0] = 7 // the data is shared
	if n.Data[0] != 7 {
		t.Error("Reshape copied the data")
	}
	if _, err := n.Reshape([]uint64{4}); err == nil {
		t.Error("reshaped 6 elements to 4")
	}
	// 2^32 × 2^32 elements is 0 in uint64 arithmetic, which is not 0
	// elements; with a zero length it is.
	empty, _ := FromSlice([]uint64{0}, []int16{})
	if r, err := empty.Reshape([]uint64{1 << 32, 1 << 32}); err == nil {
		t.Errorf("reshaped 0 elements to %v", r.Shape)
	}
	if r, err := empty.Reshape([]uint64{0, 1 << 63}); err != nil || r.Len() != 0 {
		t.Errorf("0 elements to [0 2^63]: %v, %v", r, err)
	}
	scalar, _ := FromSlice([]uint64{}, []int16{5})
	if r, err := scalar.Reshape([]uint64{1, 1}); err != nil || r.Len() != 1 {
		t.Errorf("0-d to [1 1]: %v, %v", r, err)
	}
	if r, err := s.Reshape([]uint64{1, 2}); err != nil || !slices.Equal(r.Strings, []string{"a", "b"}) {
		t.Errorf("strings to [1 2]: %v, %v", r, err)
	}
}

func TestFloat64s(t *testing.T) {
	half, err := FromValues([]uint64{3}, MustDataType("float16"), []float64{0.5, -2, math.Inf(1)})
	if err != nil {
		t.Fatal(err)
	}
	dtt, err := ParseDataTypeJSON([]byte(`{"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}}`))
	if err != nil {
		t.Fatal(err)
	}
	dt, err := FromValues([]uint64{2}, dtt, []int64{-1, 86400})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		n    func() (*NDArray, error)
		want []float64
	}{
		{"bool", func() (*NDArray, error) { return FromSlice([]uint64{2}, []bool{true, false}) }, []float64{1, 0}},
		{"int8", func() (*NDArray, error) { return FromSlice([]uint64{2}, []int8{-128, 127}) }, []float64{-128, 127}},
		{"uint64", func() (*NDArray, error) { return FromSlice([]uint64{1}, []uint64{1 << 63}) }, []float64{1 << 63}},
		{"float32", func() (*NDArray, error) { return FromSlice([]uint64{1}, []float32{-1.5}) }, []float64{-1.5}},
		{"float16", func() (*NDArray, error) { return half, nil }, []float64{0.5, -2, math.Inf(1)}},
		{"datetime64", func() (*NDArray, error) { return dt, nil }, []float64{-1, 86400}},
	} {
		n, err := tc.n()
		if err != nil {
			t.Fatal(err)
		}
		got, err := n.Float64s()
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, %v", tc.name, got, err)
		}
	}
	s, _ := FromStrings([]uint64{1}, []string{"x"})
	c, _ := FromSlice([]uint64{1}, []complex64{1})
	for _, n := range []*NDArray{s, c} {
		if _, err := n.Float64s(); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: %v", n.DataType.Name, err)
		}
	}
	bad := &NDArray{Shape: []uint64{3}, DataType: MustDataType("int16"), Data: make([]byte, 4)}
	if _, err := bad.Float64s(); err == nil {
		t.Error("4 bytes accepted as 3 int16 values")
	}
}

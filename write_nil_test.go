package zarr

import (
	"context"
	"fmt"
	"testing"
)

// TestWritesRefuseNilData checks that each way of writing to an array
// returns an error for nil data or a nil mask, and none of them panics.
func TestWritesRefuseNilData(t *testing.T) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "uint8"}, nil)
	must(t, err)
	mask, err := FromSlice([]uint64{4}, []bool{true, false, false, true})
	must(t, err)
	data, err := FromSlice([]uint64{2}, []uint8{1, 2})
	must(t, err)
	for _, tc := range []struct {
		name  string
		write func() error
	}{
		{"Set", func() error { return a.Set(ctx, nil) }},
		{"Write", func() error { return a.Write(ctx, []uint64{0}, nil) }},
		{"SetCoordinates", func() error { return a.SetCoordinates(ctx, nil, []int64{0, 3}) }},
		{"SetMask", func() error { return a.SetMask(ctx, nil, mask) }},
		{"SetMask with a nil mask", func() error { return a.SetMask(ctx, data, nil) }},
		{"SetBlocks", func() error { return a.SetBlocks(ctx, nil, Index(0)) }},
		{"Append", func() error { return a.Append(ctx, nil, 0) }},
	} {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s panicked: %v", tc.name, r)
				}
			}()
			if tc.write() == nil {
				t.Errorf("%s returned no error", tc.name)
			}
		}()
	}
	got, err := a.ReadAll(ctx)
	must(t, err)
	if fmt.Sprint(got.Data) != "[0 0 0 0]" {
		t.Errorf("the array holds %v after writes that were refused", got.Data)
	}
}

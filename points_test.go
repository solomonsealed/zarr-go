package zarr

import (
	"context"
	"fmt"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

// Points and masks write and read what a plain loop over the points does, also
// with repeated points, of which the last value is stored.
func TestPointSelections(t *testing.T) {
	ctx := context.Background()
	const rows, cols, n = 90, 130, 4000
	for _, c := range []struct {
		name string
		spec ArraySpec
	}{
		{"chunks", ArraySpec{ChunkShape: []uint64{16, 25}}},
		{"shards", ArraySpec{ChunkShape: []uint64{5, 8}, ShardShape: []uint64{30, 40}}},
	} {
		t.Run(c.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(138, 0))
			c.spec.Shape, c.spec.DataType, c.spec.FillValue = []uint64{rows, cols}, "int32", -1
			a, err := CreateArray(ctx, NewMemoryStore(), "a", c.spec, nil)
			must(t, err)
			model := slices.Repeat([]int32{-1}, rows*cols)
			ys, xs, vals := make([]int64, n), make([]int64, n), make([]int32, n)
			for i := range n {
				y, x := rng.IntN(rows), rng.IntN(cols)
				if i > 0 && i%3 == 0 { // the same point again, a little later
					j := rng.IntN(i)
					y, x = int(ys[j]+rows)%rows, int(xs[j]+cols)%cols
				}
				ys[i], xs[i], vals[i] = int64(y), int64(x), int32(i)
				if i%5 == 0 {
					ys[i], xs[i] = ys[i]-rows, xs[i]-cols // counted from the end
				}
				model[y*cols+x] = vals[i]
			}
			data, err := FromSlice([]uint64{n}, vals)
			must(t, err)
			must(t, a.SetCoordinates(ctx, data, ys, xs))

			set := make([]bool, rows*cols)
			var masked []int32
			for i := range set {
				if set[i] = rng.IntN(3) == 0; set[i] {
					masked = append(masked, int32(-i))
					model[i] = int32(-i)
				}
			}
			mask, err := FromSlice([]uint64{rows, cols}, set)
			must(t, err)
			if data, err = FromSlice([]uint64{uint64(len(masked))}, masked); err != nil {
				t.Fatal(err)
			}
			must(t, a.SetMask(ctx, data, mask))

			all, err := a.ReadAll(ctx)
			must(t, err)
			if got, _ := Convert[int32](all); !slices.Equal(got, model) {
				t.Error("the array holds other values than the model")
			}
			got, err := a.GetMask(ctx, mask)
			must(t, err)
			if got, _ := Convert[int32](got); !slices.Equal(got, masked) {
				t.Error("GetMask returns other values than were set")
			}
			if got, err = a.GetCoordinates(ctx, ys, xs); err != nil {
				t.Fatal(err)
			}
			points, _ := Convert[int32](got)
			for i := range points {
				if want := model[(ys[i]+rows)%rows*cols+(xs[i]+cols)%cols]; points[i] != want {
					t.Fatalf("point %d at %d, %d is %d, want %d", i, ys[i], xs[i], points[i], want)
				}
			}
			for what, err := range map[string]error{
				"too many values": a.SetMask(ctx, data, oneOf(t, rows, cols)),
				"no mask":         a.SetMask(ctx, data, nil),
			} {
				if err == nil {
					t.Errorf("%s: no error", what)
				}
			}
		})
	}
}

// oneOf returns a mask with one element set.
func oneOf(t *testing.T, rows, cols uint64) *NDArray {
	t.Helper()
	set := make([]bool, rows*cols)
	set[7] = true
	mask, err := FromSlice([]uint64{rows, cols}, set)
	must(t, err)
	return mask
}

// Selecting points does not allocate for each of them.
func TestPointSelectionAllocations(t *testing.T) {
	ctx := context.Background()
	const side, n = 1024, 50_000
	for _, shard := range [][]uint64{nil, {512, 512}} {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{side, side}, ChunkShape: []uint64{128, 128}, ShardShape: shard, DataType: "float32", Compressors: []CodecSpec{}}, nil)
		must(t, err)
		must(t, WriteFrom(ctx, a, []uint64{0, 0}, []uint64{side, side}, slices.Repeat([]float32{1}, side*side)))
		rng := rand.New(rand.NewPCG(138, 1))
		ys, xs, set := make([]int64, n), make([]int64, n), make([]bool, side*side)
		for i := range n {
			ys[i], xs[i] = rng.Int64N(side), rng.Int64N(side)
			set[ys[i]*side+xs[i]] = true
		}
		mask, err := FromSlice([]uint64{side, side}, set)
		must(t, err)
		one, err := FromSlice([]uint64{1}, []float32{2})
		must(t, err)
		for name, run := range map[string]func() error{
			"GetCoordinates": func() error { _, err := a.GetCoordinates(ctx, ys, xs); return err },
			"SetCoordinates": func() error { return a.SetCoordinates(ctx, one, ys, xs) },
			"GetMask":        func() error { _, err := a.GetMask(ctx, mask); return err },
			"SetMask":        func() error { return a.SetMask(ctx, one, mask) },
		} {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			must(t, run())
			runtime.ReadMemStats(&after)
			if got := after.Mallocs - before.Mallocs; got > n/2 {
				t.Errorf("shards %v, %s: %d allocations for %d points", shard, name, got, n)
			}
		}
	}
}

// The number of a chunk in the grid of a huge array can exceed 64 bits. Here
// chunk (2^24, 0) would get the number of chunk (0, 0).
func TestPointsOfHugeArray(t *testing.T) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{1 << 30, 1 << 41}, ChunkShape: []uint64{1, 1}, DataType: "uint8"}, nil)
	must(t, err)
	ys, xs := []int64{0, 1 << 24, 0, 1 << 24}, []int64{0, 0, 1<<40 - 1, 0}
	data, err := FromSlice([]uint64{4}, []uint8{1, 2, 3, 4})
	must(t, err)
	must(t, a.SetCoordinates(ctx, data, ys, xs))
	got, err := a.GetCoordinates(ctx, ys, xs)
	must(t, err)
	if fmt.Sprint(got.Data) != "[1 4 3 4]" {
		t.Errorf("read %v, want [1 4 3 4]", got.Data)
	}
}

package zarr

import (
	"context"
	"slices"
	"testing"
)

func TestMaskReadsAndBroadcastWrites(t *testing.T) {
	ctx := context.Background()
	shape := []uint64{2, 3, 4}
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{
		Shape: shape, ChunkShape: []uint64{1, 1, 2}, ShardShape: []uint64{2, 2, 4}, DataType: "uint8",
	}, nil)
	must(t, err)
	rows, err := FromSlice([]uint64{2, 1}, []uint8{5, 7})
	must(t, err)
	must(t, a.Set(ctx, rows, All(), Index(1), All()))
	value, err := FromSlice([]uint64{}, []uint8{9})
	must(t, err)
	must(t, a.SetCoordinates(ctx, value, []int64{1, 0}, []int64{0, 2}, []int64{3, 1}))

	all := []uint8{0, 0, 0, 0, 5, 5, 5, 5, 0, 9, 0, 0, 0, 0, 0, 9, 7, 7, 7, 7, 0, 0, 0, 0}
	mask, err := FromSlice(shape, make([]bool, len(all)))
	must(t, err)
	check := func(want []uint8) {
		t.Helper()
		got, err := a.GetMask(ctx, mask)
		must(t, err)
		if !slices.Equal(got.Shape, []uint64{uint64(len(want))}) || !slices.Equal(got.Data, want) {
			t.Fatalf("mask returned shape %v and %v, want flat %v", got.Shape, got.Data, want)
		}
	}
	check(nil)
	for _, i := range []int{4, 9, 10, 15, 18} {
		mask.Data[i] = 1
	}
	check([]uint8{5, 9, 0, 9, 7})
	for i := range mask.Data {
		mask.Data[i] = 1
	}
	check(all)
}

func BenchmarkMaskAndBroadcast(b *testing.B) {
	ctx := context.Background()
	shape := []uint64{256, 256}
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{
		Shape: shape, ChunkShape: []uint64{64, 64}, DataType: "uint8",
	}, nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		set  func(int) bool
	}{
		{"empty", func(int) bool { return false }},
		{"sparse", func(i int) bool { return i%101 == 0 }},
		{"clustered", func(i int) bool { return i/256 < 64 && i%256 < 64 }},
		{"dense", func(i int) bool { return i%8 != 0 }},
		{"full", func(int) bool { return true }},
	} {
		b.Run(tc.name, func(b *testing.B) {
			data := make([]bool, 256*256)
			for i := range data {
				data[i] = tc.set(i)
			}
			mask, err := FromSlice(shape, data)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := a.GetMask(ctx, mask); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	b.Run("broadcast-scalar", func(b *testing.B) {
		value, err := FromSlice([]uint64{}, []uint8{0})
		if err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		for b.Loop() {
			if err := a.Set(ctx, value); err != nil {
				b.Fatal(err)
			}
		}
	})
}

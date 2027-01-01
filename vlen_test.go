package zarr

import (
	"context"
	"fmt"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// Items of all lengths are decoded as they were encoded, and a chunk that ends
// inside an item is refused.
func TestVlenItems(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(159, 0))
	for range 300 {
		items := make([]string, 1+rng.IntN(200))
		longest := []int{1, 20, 300, 5000, 20000}[rng.IntN(5)]
		for i := range items {
			b := make([]byte, rng.IntN(longest))
			for k := range b {
				b[k] = byte(i + k)
			}
			items[i] = string(b)
		}
		spec := ChunkSpec{Shape: []uint64{uint64(len(items))}, DataType: MustDataType("variable_length_bytes")}
		enc, err := vlenCodec{}.Encode(ctx, &NDArray{Shape: spec.Shape, DataType: spec.DataType, Strings: items}, spec)
		must(t, err)
		dec, err := vlenCodec{}.Decode(ctx, enc, spec)
		must(t, err)
		if !slices.Equal(dec.Strings, items) {
			t.Fatal("decoded other items")
		}
		if _, err := (vlenCodec{}).Decode(ctx, enc[:rng.IntN(len(enc))], spec); err == nil {
			t.Fatal("a truncated chunk was decoded")
		}
	}
}

// Reading strings does not allocate each of them, and a few that are kept do not
// keep the others in memory.
func TestStringReadAllocations(t *testing.T) {
	ctx := context.Background()
	const n = 1 << 18
	names := make([]string, n)
	for i := range names {
		names[i] = fmt.Sprintf("station-%06d", i)
	}
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{Shape: []uint64{n}, ChunkShape: []uint64{1 << 16}, DataType: "string"}, nil)
	must(t, err)
	d, err := FromStrings([]uint64{n}, names)
	must(t, err)
	must(t, a.Set(ctx, d))

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	got, err := a.ReadAll(ctx)
	runtime.ReadMemStats(&after)
	must(t, err)
	if !slices.Equal(got.Strings, names) {
		t.Fatal("read other strings")
	}
	if allocs := after.Mallocs - before.Mallocs; allocs > n/20 {
		t.Errorf("reading %d strings takes %d allocations", n, allocs)
	}

	heap := func() int64 {
		runtime.GC()
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return int64(m.HeapAlloc)
	}
	var kept []string
	for i := 0; i < n; i += n / 64 {
		kept = append(kept, got.Strings[i])
	}
	with := heap() // without got, which is not used from here on
	for i := range kept {
		kept[i] = strings.Clone(kept[i])
	}
	if extra := with - heap(); extra > 1<<20 {
		t.Errorf("64 strings keep %d KiB of others", extra>>10)
	}
	runtime.KeepAlive(kept)
}

package zarr

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"
)

// missingArrays calls f with arrays of 24 x 24 elements that lack the same
// elements in different ways: a chunk, a whole shard, inner chunks of a shard,
// and inner chunks of an inner shard. vals is what each array holds. Three
// corners of 6 x 6 elements are written and the rest is missing.
func missingArrays(t *testing.T, fill float32, f func(t *testing.T, a *Array, s *hashStore, vals []float32)) {
	ctx := context.Background()
	const side = 24
	nested := []CodecSpec{CodecJSON("sharding_indexed", `{"chunk_shape": [6, 6], "codecs": [{"name": "sharding_indexed", "configuration": {
		"chunk_shape": [3, 3],
		"codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
		"index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}}],
		"index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}`)}
	for _, c := range []struct {
		name string
		spec ArraySpec
		opts Options
	}{
		{"chunks", ArraySpec{ChunkShape: []uint64{6, 6}}, Options{}},
		{"uncompressed", ArraySpec{ChunkShape: []uint64{6, 6}, Compressors: []CodecSpec{}}, Options{}},
		{"shards", ArraySpec{ChunkShape: []uint64{3, 3}, ShardShape: []uint64{12, 12}}, Options{}},
		{"kept index", ArraySpec{ChunkShape: []uint64{3, 3}, ShardShape: []uint64{12, 12}}, Options{ShardIndexCacheBytes: 1 << 20}},
		{"nested shards", ArraySpec{ChunkShape: []uint64{12, 12}, Codecs: nested}, Options{}},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := &hashStore{MemoryStore: NewMemoryStore()}
			c.spec.Shape, c.spec.DataType, c.spec.FillValue = []uint64{side, side}, "float32", fill
			if fill != fill {
				c.spec.FillValue = "NaN"
			}
			a, err := CreateArray(ctx, s, "a", c.spec, &CreateOptions{Options: c.opts})
			must(t, err)
			vals := slices.Repeat([]float32{fill}, side*side)
			for _, corner := range [][]uint64{{0, 0}, {6, 6}, {12, 3}} {
				part := make([]float32, 36)
				for i := range part {
					part[i] = float32(i + 1)
					vals[(int(corner[0])+i/6)*side+int(corner[1])+i%6] = part[i]
				}
				must(t, WriteFrom(ctx, a, corner, []uint64{6, 6}, part))
			}
			if c.name == "uncompressed" {
				a.parts.Store(partsWork) // parts of chunks are read, though they are small
			}
			f(t, a, s, vals)
		})
	}
}

func sameFloats(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

// What is missing reads as the fill value, with every way to read, whatever the
// slice to read into held.
func TestMissingReadsAsFill(t *testing.T) {
	ctx := context.Background()
	for _, fill := range []float32{0, float32(math.Copysign(0, -1)), -9999, float32(math.NaN())} {
		t.Run(fmt.Sprint(fill), func(t *testing.T) {
			missingArrays(t, fill, func(t *testing.T, a *Array, _ *hashStore, vals []float32) {
				check := func(what string, got []float32, err error, rows, cols []int) {
					t.Helper()
					must(t, err)
					var want []float32
					for _, r := range rows {
						for _, c := range cols {
							want = append(want, vals[r*24+c])
						}
					}
					if !sameFloats(got, want) {
						t.Errorf("%s: read %v, want %v", what, got, want)
					}
				}
				values := func(n *NDArray, err error) ([]float32, error) {
					if err != nil {
						return nil, err
					}
					return Convert[float32](n)
				}
				span := func(from, to, step int) (at []int) {
					for i := from; i < to; i += step {
						at = append(at, i)
					}
					return at
				}
				all := span(0, 24, 1)
				for range 2 { // the second time with kept indexes
					for _, r := range [][4]int{{0, 0, 24, 24}, {0, 0, 12, 12}, {1, 2, 11, 21}, {13, 14, 5, 5}, {4, 7, 1, 9}, {0, 5, 24, 1}} {
						start, count := []uint64{uint64(r[0]), uint64(r[1])}, []uint64{uint64(r[2]), uint64(r[3])}
						rows, cols := span(r[0], r[0]+r[2], 1), span(r[1], r[1]+r[3], 1)
						dst := slices.Repeat([]float32{77}, r[2]*r[3])
						err := ReadInto(ctx, a, start, count, dst)
						check(fmt.Sprint("ReadInto ", r), dst, err, rows, cols)
						got, err := values(a.Read(ctx, start, count))
						check(fmt.Sprint("Read ", r), got, err, rows, cols)
					}
					got, err := values(a.Get(ctx, SliceStep(1, 23, 2), SliceStep(0, 24, 5)))
					check("steps", got, err, span(1, 23, 2), span(0, 24, 5))
					got, err = values(a.Get(ctx, Indices(20, 3, 3, 11), All()))
					check("Indices", got, err, []int{20, 3, 3, 11}, all)
					got, err = values(a.GetBlocks(ctx, Index(0), All()))
					_, height := a.meta.grid.span(0, 0)
					check("GetBlocks", got, err, span(0, int(height), 1), all)

					var rows, cols []int64
					mask := make([]bool, 24*24)
					var want []float32
					for i := 0; i < len(mask); i += 7 {
						mask[i] = true
						rows, cols, want = append(rows, int64(i/24)), append(cols, int64(i%24)), append(want, vals[i])
					}
					if got, err = values(a.GetCoordinates(ctx, rows, cols)); err != nil || !sameFloats(got, want) {
						t.Errorf("GetCoordinates: read %v, %v, want %v", got, err, want)
					}
					m, err := FromSlice([]uint64{24, 24}, mask)
					must(t, err)
					if got, err = values(a.GetMask(ctx, m)); err != nil || !sameFloats(got, want) {
						t.Errorf("GetMask: read %v, %v, want %v", got, err, want)
					}
				}
			})
		})
	}
}

// A read asks for the first chunk at once, and not after filling its whole
// result with the fill value.
func TestReadDoesNotFillFirst(t *testing.T) {
	ctx := context.Background()
	missingArrays(t, -9999, func(t *testing.T, a *Array, s *hashStore, vals []float32) {
		old := slices.Repeat([]float32{77}, len(vals))
		dst := slices.Clone(old)
		s.reset(func(calls int) {
			if calls == 1 && !sameFloats(dst, old) {
				t.Error("the destination was written before the first request")
			}
		})
		must(t, ReadInto(ctx, a, []uint64{0, 0}, []uint64{24, 24}, dst))
		if !sameFloats(dst, vals) {
			t.Errorf("read %v, want %v", dst, vals)
		}
	})
}

// A shard that is deleted after its index was read is a missing one, and
// nothing that the destination held before stays.
func TestShardDeletedDuringReadInto(t *testing.T) {
	ctx := context.Background()
	for _, fill := range []float32{0, -9999} {
		missingArrays(t, fill, func(t *testing.T, a *Array, s *hashStore, _ []float32) {
			if a.pipe.sharding() == nil {
				t.Skip("no shards")
			}
			s.reset(func(calls int) {
				if calls == 1 {
					must(t, s.Delete(ctx, "a/c/0/0"))
				}
			})
			dst := slices.Repeat([]float32{77}, 5*5) // not all of the shard's inner chunks
			must(t, ReadInto(ctx, a, []uint64{0, 0}, []uint64{5, 5}, dst))
			if !sameFloats(dst, slices.Repeat([]float32{fill}, 5*5)) {
				t.Errorf("fill value %v: read %v", fill, dst)
			}
		})
	}
}

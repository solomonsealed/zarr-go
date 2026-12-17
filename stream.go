package zarr

import (
	"context"
	"iter"
	"slices"
)

// RegionChunk is the part of a stored chunk or shard inside a requested
// region. Start is its absolute array position and Values.Shape is its
// extent. Each result owns its position and values.
type RegionChunk struct {
	Start  []uint64
	Values *NDArray
}

// StreamChunks decodes the region at start with extent count one chunk or
// shard at a time, in C order of chunk coordinates. It yields fill values
// for missing chunks and clips each result to the region. Callers may keep
// the yielded data. The next chunk is not read until the caller continues;
// any reads needed within a shard follow the array's usual concurrency
// limit. Early break stops iteration immediately. Invalid regions, read
// failures, and cancellation yield one error and stop.
func (a *Array) StreamChunks(ctx context.Context, start, count []uint64) iter.Seq2[RegionChunk, error] {
	start, count = slices.Clone(start), slices.Clone(count)
	return func(yield func(RegionChunk, error) bool) {
		if err := ctx.Err(); err != nil {
			yield(RegionChunk{}, err)
			return
		}
		sel, err := a.regionSelection(start, count)
		if err != nil {
			yield(RegionChunk{}, err)
			return
		}
		dims, err := normalizeSelection(sel, a.meta.Shape)
		if err != nil {
			yield(RegionChunk{}, err)
			return
		}
		for task := range orthoTasks(ctx, a.meta.grid, dims) {
			proj := task.proj.(orthoProj)
			position := make([]uint64, len(proj))
			shape := make([]uint64, len(proj))
			for d, p := range proj {
				position[d] = start[d] + p.out
				shape[d] = p.n
			}
			values, err := a.Read(ctx, position, shape)
			if err != nil {
				yield(RegionChunk{}, err)
				return
			}
			if !yield(RegionChunk{Start: position, Values: values}, nil) {
				return
			}
		}
		if err := ctx.Err(); err != nil {
			yield(RegionChunk{}, err)
		}
	}
}

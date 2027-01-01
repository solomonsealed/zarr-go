package zarr

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"sync"
	"sync/atomic"
)

// Options tunes array access.
type Options struct {
	// MaxVlenChunkBytes limits reads of vlen-utf8 and vlen-bytes chunks
	// after decompression, including the count and per-item lengths.
	// In sharded arrays it limits each inner chunk and, through them, what
	// a compressor behind the shard may decompress to. Zero or negative
	// adds no limit. This does not limit the whole read.
	MaxVlenChunkBytes int
	// Concurrency bounds the store calls each read or write has in
	// progress at once, those reading parts of shards included, and those
	// of a call that opens, lists, creates or overwrites nodes. It also
	// bounds the chunks a read or write decodes or encodes at once: in a
	// sharded array, the inner chunks of all shards together. Zero means 16.
	Concurrency int
	// WriteEmptyChunks stores chunks that hold only the fill value instead
	// of deleting them (zarr-python's write_empty_chunks).
	WriteEmptyChunks bool
	// MaxElementBytes refuses a fixed-size data type wider than this many
	// bytes before allocating its fill value. Zero allows any supported
	// type. This does not limit variable-length values or whole chunks.
	MaxElementBytes int
	// ShardIndexCacheBytes is how much memory the array may use to keep the
	// indexes of the shards it read last: 16 bytes for each inner chunk of a
	// shard. The next read of a part of such a shard takes one request
	// instead of two. Zero keeps none.
	//
	// This needs a store that reports versions (see ReportValue), as those of
	// httpstore do if the server sends strong ETags, and has no effect with
	// others. An index is only used together with inner chunks of the same
	// version of the shard. If the shard was rewritten or deleted, by this
	// program or another, the read finds out and reads the new index.
	ShardIndexCacheBytes int
}

// Array is a Zarr array (format 2 or 3). It is safe for concurrent use,
// except Resize, Append and SetAttributes, which change the metadata.
// Concurrent writes to the same chunk are not coordinated, and a read of
// part of a shard that is being rewritten (index first, then inner chunks)
// may fail or return inconsistent data.
type Array struct {
	meta            *Metadata
	src             ChunkSource
	pipe            *pipeline
	elem            ChunkSpec // data type and fill value of chunks
	concurrency     int
	writeEmpty      bool
	maxElementBytes int
	// noWrites, if set, is why the chunks cannot be written: their keys,
	// in the store, are not all distinct.
	noWrites error
	indexes  *indexCache  // nil without Options.ShardIndexCacheBytes
	parts    atomic.Int32 // see readRaw

	// For arrays opened from a store.
	store Store
	path  string
	mu    sync.Mutex // serializes metadata updates
}

// NewArray opens an array from its metadata document (zarr.json, or a v2
// .zarray) and a source of its chunks. It is the low-level entry point
// for storage systems that address chunks by coordinates, like Icechunk;
// OpenArray reads arrays from a Store.
func NewArray(doc []byte, src ChunkSource, opts *Options) (*Array, error) {
	meta, err := ParseMetadataWithOptions(doc, opts)
	if err != nil {
		return nil, err
	}
	return NewArrayFromMetadata(meta, src, opts)
}

// NewArrayFromMetadata opens an array from parsed metadata and a chunk source.
func NewArrayFromMetadata(meta *Metadata, src ChunkSource, opts *Options) (*Array, error) {
	a := &Array{meta: meta, src: src, concurrency: 16}
	if opts != nil {
		if opts.Concurrency > 0 {
			a.concurrency = opts.Concurrency
		}
		if err := opts.checkElementSize(meta.DataType); err != nil {
			return nil, err
		}
		a.maxElementBytes = opts.MaxElementBytes
		a.writeEmpty = opts.WriteEmptyChunks
		if opts.ShardIndexCacheBytes > 0 {
			a.indexes = &indexCache{limit: opts.ShardIndexCacheBytes}
		}
	}
	var err error
	if a.pipe, a.elem, err = chunkPipeline(meta); err != nil {
		return nil, err
	}
	if opts != nil {
		a.pipe.setOptions(opts)
	}
	if s, ok := src.(writableStoreChunks); ok {
		a.noWrites = s.enc.uniqueKeys(len(meta.Shape))
	}
	return a, nil
}

// chunkWriter returns the writer of the array's chunks, or an error
// wrapping ErrReadOnly if they cannot be written.
func (a *Array) chunkWriter() (ChunkWriter, error) {
	w, ok := a.src.(ChunkWriter)
	switch {
	case !ok:
		return nil, fmt.Errorf("%w: array chunks are not writable", ErrReadOnly)
	case a.noWrites != nil:
		return nil, fmt.Errorf("%w: %w", ErrReadOnly, a.noWrites)
	}
	return w, nil
}

// chunkPipeline builds the codec pipeline of an array's chunks and returns
// it with the spec of the chunks that enter it.
func chunkPipeline(meta *Metadata) (*pipeline, ChunkSpec, error) {
	elem := meta.chunkSpec()
	if err := meta.checkChunkSize(); err != nil {
		return nil, elem, err
	}
	build := func(specs []CodecSpec, v2 bool) (*pipeline, ChunkSpec, error) {
		return resolveFill(elem, func(in ChunkSpec) (*pipeline, error) { return buildPipeline(specs, in, v2) })
	}
	if meta.ZarrFormat != 2 {
		return build(meta.Codecs, false)
	}
	var specs []CodecSpec
	if meta.Order == "F" && len(meta.Shape) > 1 {
		order := make([]int, len(meta.Shape))
		for i := range order {
			order[i] = len(order) - 1 - i
		}
		specs = append(specs, Transpose(order))
	}
	specs = append(specs, meta.Filters...)
	if meta.Compressor != nil {
		specs = append(specs, *meta.Compressor)
	}
	return build(specs, true)
}

// setOptions reaches the innermost serializer even if other codecs
// surround the sharding codecs.
func (p *pipeline) setOptions(opts *Options) {
	if sc := p.shard(); sc != nil {
		sc.writeEmpty = opts.WriteEmptyChunks
		sc.innerPipe.setOptions(opts)
	} else if _, ok := p.ab.(vlenCodec); ok {
		p.ab = vlenCodec{maxBytes: opts.MaxVlenChunkBytes}
	}
}

// Metadata returns the parsed metadata. It is the array's own, not a copy:
// callers must not change it (Attributes included), since the array reads
// and writes by it. Array.Attributes returns a copy of the attributes.
func (a *Array) Metadata() *Metadata { return a.meta }

// Path returns the array's path in its store ("" for the root or for
// arrays opened with NewArray).
func (a *Array) Path() string { return a.path }

// ZarrFormat returns 2 or 3.
func (a *Array) ZarrFormat() int { return a.meta.ZarrFormat }

// Shape returns the array shape.
func (a *Array) Shape() []uint64 { return slices.Clone(a.meta.Shape) }

// NDim returns the number of dimensions.
func (a *Array) NDim() int { return len(a.meta.Shape) }

// DataType returns the element type.
func (a *Array) DataType() DataType { return a.meta.DataType }

// FillValue returns the fill value as a 0-d array.
func (a *Array) FillValue() *NDArray { return a.meta.FillValueArray() }

// Attributes returns a copy of the user attributes, which the caller may
// change.
func (a *Array) Attributes() map[string]any { return copyAttributes(a.meta.Attributes) }

// DimensionNames returns the dimension names ("" for unnamed dimensions).
func (a *Array) DimensionNames() []string {
	out := make([]string, len(a.meta.Shape))
	for i, n := range a.meta.DimensionNames {
		if n != nil && i < len(out) {
			out[i] = *n
		}
	}
	return out
}

// ChunkGridShape returns the number of chunks (shards, for sharded
// arrays) along each dimension.
func (a *Array) ChunkGridShape() []uint64 { return a.meta.GridShape() }

// Chunks returns the shape of the chunks read and written as a unit: the
// inner chunk shape for sharded arrays (zarr-python's Array.chunks); nil
// for rectilinear grids.
func (a *Array) Chunks() []uint64 {
	if sc := a.pipe.sharding(); sc != nil {
		return slices.Clone(sc.inner)
	}
	return slices.Clone(a.meta.ChunkShape)
}

// Shards returns the shard shape of a sharded array, else nil.
func (a *Array) Shards() []uint64 {
	if a.pipe.sharding() != nil {
		return slices.Clone(a.meta.ChunkShape)
	}
	return nil
}

func (a *Array) chunkSpec(coords []uint64) (start []uint64, spec ChunkSpec) {
	start, shape := a.meta.ChunkBounds(coords)
	return start, a.elem.withShape(shape)
}

func (a *Array) chunkBytes(coords []uint64) byteSource {
	c := slices.Clone(coords)
	return func(ctx context.Context, r ByteRange) ([]byte, bool, error) {
		return a.src.GetChunk(ctx, c, r)
	}
}

func (a *Array) checkCoords(coords []uint64) error {
	if len(coords) != len(a.meta.Shape) {
		return fmt.Errorf("zarr: chunk coordinates %v do not match %d dimensions", coords, len(a.meta.Shape))
	}
	for d, c := range coords {
		if c >= a.meta.grid.numChunks(d, a.meta.Shape[d]) {
			return fmt.Errorf("zarr: chunk coordinates %v out of range", coords)
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Reading

// Get reads an orthogonal selection, one selector per dimension (fewer
// selectors select all of the remaining dimensions). Index selectors drop
// their dimension, so selecting a single element returns a 0-d array.
func (a *Array) Get(ctx context.Context, sel ...DimSelector) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ds, err := normalizeSelection(sel, a.meta.Shape)
	if err != nil {
		return nil, err
	}
	shape := make([]uint64, len(ds))
	var squeezed []uint64
	for d, s := range ds {
		shape[d] = s.len()
		if !s.squeeze {
			squeezed = append(squeezed, s.len())
		}
	}
	if !canAllocate(shape, a.meta.DataType) {
		return nil, fmt.Errorf("zarr: selection of shape %v is too large", squeezed)
	}
	out := newZeroed(shape, a.meta.DataType)
	if err := a.readTasks(ctx, orthoTasks(ctx, a.meta.grid, ds), out, stridesOf(shape), a.fillOfZeroed()); err != nil {
		return nil, err
	}
	if squeezed == nil {
		squeezed = []uint64{}
	}
	out.Shape = squeezed
	return out, nil
}

// SelectionShape returns the shape Get would return for sel, without
// reading anything (e.g. to bound the size of a request).
func (a *Array) SelectionShape(sel ...DimSelector) ([]uint64, error) {
	ds, err := normalizeSelection(sel, a.meta.Shape)
	if err != nil {
		return nil, err
	}
	shape := []uint64{}
	for _, s := range ds {
		if !s.squeeze {
			shape = append(shape, s.len())
		}
	}
	return shape, nil
}

// Read reads the region starting at start with extent count.
func (a *Array) Read(ctx context.Context, start, count []uint64) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sel, err := a.regionSelection(start, count)
	if err != nil {
		return nil, err
	}
	return a.Get(ctx, sel...)
}

// ReadAll reads the whole array.
func (a *Array) ReadAll(ctx context.Context) (*NDArray, error) { return a.Get(ctx) }

func (a *Array) regionSelection(start, count []uint64) ([]DimSelector, error) {
	nd := len(a.meta.Shape)
	if len(start) != nd || len(count) != nd {
		return nil, fmt.Errorf("zarr: region has %d/%d dimensions, array has %d", len(start), len(count), nd)
	}
	sel := make([]DimSelector, nd)
	for d := range start {
		if start[d]+count[d] > a.meta.Shape[d] || start[d]+count[d] < start[d] {
			return nil, fmt.Errorf("zarr: region [%d, %d) out of bounds for dimension %d of length %d", start[d], start[d]+count[d], d, a.meta.Shape[d])
		}
		sel[d] = SliceSelector{int64(start[d]), int64(start[d] + count[d]), 1}
	}
	return sel, nil
}

// GetCoordinates reads individual points (zarr-python's
// get_coordinate_selection / vindex): coords holds one index list per
// dimension, all of the same length (a list of length 1 is broadcast).
// The result is 1-D, in the order of the points.
func (a *Array) GetCoordinates(ctx context.Context, coords ...[]int64) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	points, err := a.points(coords)
	if err != nil {
		return nil, err
	}
	out := newZeroed([]uint64{uint64(len(points))}, a.meta.DataType)
	if err := a.readTasks(ctx, slices.Values(pointTasks(a.meta.grid, a.NDim(), points)), out, []uint64{1}, a.fillOfZeroed()); err != nil {
		return nil, err
	}
	return out, nil
}

// GetMask reads the elements where mask (a bool array of the array's
// shape) is true, in C order (zarr-python's get_mask_selection).
func (a *Array) GetMask(ctx context.Context, mask *NDArray) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := a.validateMask(mask); err != nil {
		return nil, err
	}
	n := len(mask.Data) - bytes.Count(mask.Data, []byte{0})
	shape := []uint64{uint64(n)}
	switch {
	case n == 0:
		return newFilled(shape, a.meta.DataType, a.meta.fill), nil
	case n == len(mask.Data):
		out, err := a.ReadAll(ctx)
		if err != nil {
			return nil, err
		}
		out.Shape = shape
		return out, nil
	}
	if !canAllocate(shape, a.meta.DataType) {
		return nil, fmt.Errorf("zarr: selection of shape %v is too large", shape)
	}
	tasks, err := a.maskTasks(ctx, mask.Data)
	if err != nil {
		return nil, err
	}
	out := newZeroed(shape, a.meta.DataType)
	if err := a.readTasks(ctx, slices.Values(tasks), out, []uint64{1}, a.fillOfZeroed()); err != nil {
		return nil, err
	}
	return out, nil
}

// GetBlocks reads whole chunks (shards, for sharded arrays) selected by
// chunk index: Index or Slice (step 1) per dimension (zarr-python's
// get_block_selection). No dimension is dropped.
func (a *Array) GetBlocks(ctx context.Context, sel ...DimSelector) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s, err := a.blockSelection(sel)
	if err != nil {
		return nil, err
	}
	return a.Get(ctx, s...)
}

// ReadChunk decodes one complete chunk (shard, for sharded arrays),
// including any part beyond the array's edge. Missing chunks are returned
// filled with the fill value.
func (a *Array) ReadChunk(ctx context.Context, coords []uint64) (*NDArray, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := a.checkCoords(coords); err != nil {
		return nil, err
	}
	_, spec := a.chunkSpec(coords)
	var c *NDArray
	// In a pool, like other reads, so that a panic becomes an error.
	p := newPool(ctx, 1)
	p.do(func() error {
		data, ok, err := a.src.GetChunk(p.ctx, coords, ByteRange{})
		if err != nil {
			return err
		}
		if !ok {
			c = newFilled(spec.Shape, a.meta.DataType, a.meta.fill)
			return nil
		}
		if c, err = a.pipe.decodeChunk(p.ctx, data, spec, false, a.newLimiter()); err != nil {
			return fmt.Errorf("zarr: decoding chunk %v: %w", coords, err)
		}
		return nil
	})
	if err := p.wait(); err != nil {
		return nil, err
	}
	return c, nil
}

// fillOfZeroed returns what readTasks has to store for missing chunks in an
// array that newZeroed made: nothing if the fill value is zero.
func (a *Array) fillOfZeroed() *fillValue {
	if a.meta.fill.str == "" && allZero(a.meta.fill.fixed) {
		return nil
	}
	return &a.meta.fill
}

// readTasks reads the selected parts of chunks into out. Where a chunk, or an
// inner chunk of a shard, is missing, it stores fill, or nothing if that is nil.
func (a *Array) readTasks(ctx context.Context, tasks iter.Seq[chunkTask], out *NDArray, outStrides []uint64, fill *fillValue) error {
	p := newPool(ctx, a.concurrency)
	sc := a.pipe.sharding()
	// The pools of a shard's read nest in this one, so their store calls
	// share one limit, and so do the inner chunks they decode.
	io, coding := a.newLimiter(), a.newLimiter()
	raw := a.pipe.uncompressed()
	for t := range tasks {
		if !p.do(func() error {
			_, spec := a.chunkSpec(t.coords)
			if sc != nil {
				// Separate pool inside: waiting on the outer one from a
				// task could deadlock.
				if err := sc.readPartial(p.ctx, io.source(a.chunkBytes(t.coords)), spec, t.proj, out, outStrides, a.concurrency, coding, a.indexes.of(t.coords), fill); err != nil {
					return fmt.Errorf("zarr: reading shard %v: %w", t.coords, err)
				}
				return nil
			}
			if raw != nil {
				return a.readRaw(p.ctx, raw, t, spec, out, outStrides, fill)
			}
			data, ok, err := a.src.GetChunk(p.ctx, t.coords, ByteRange{})
			if err != nil {
				return err
			}
			if !ok {
				fillProjected(out, outStrides, spec.Shape, t.proj, fill)
				return nil
			}
			c, err := a.pipe.decodeChunk(p.ctx, data, spec, true, coding)
			if err != nil {
				return fmt.Errorf("zarr: decoding chunk %v: %w", t.coords, err)
			}
			gather(out, outStrides, c, t.proj)
			return nil
		}) {
			break
		}
	}
	return p.wait()
}

// What an array knows about reading parts of its uncompressed chunks: it needs
// a store that tells the size of the chunk with each part.
const (
	partsUntried int32 = iota
	partsWork
	partsUseless
)

// partGain is how many bytes a part has to save, beyond its own size, while
// partsUntried. If the store does not tell the size, the part was read in vain
// and the whole chunk takes another request. About this many bytes arrive in
// the time of a request.
const partGain = 1 << 20

// readRaw reads the selected part of an uncompressed chunk into out. It asks
// only for the bytes from the first selected element to the last one. But a
// chunk of the wrong size has to be an error all the same: if the store does
// not tell the right size with the part, or cannot return it, the whole chunk
// is read and checked. For a missing chunk it stores fill, as readTasks does.
func (a *Array) readRaw(ctx context.Context, b *bytesCodec, t chunkTask, spec ChunkSpec, out *NDArray, outStrides []uint64, fill *fillValue) error {
	es := uint64(spec.DataType.Size)
	lo, hi := t.proj.extent(spec.Shape)
	size, part := int64(numElements(spec.Shape)*es), int64((hi-lo)*es)
	known := a.parts.Load()
	tried := known == partsWork && part < size || known == partsUntried && size-2*part >= partGain
	if tried {
		ctx, info := expectReport(ctx)
		data, ok, err := a.src.GetChunk(ctx, t.coords, ByteRange{Offset: int64(lo * es), Length: part})
		switch {
		case errors.Is(err, ErrOutOfRange), errors.Is(err, errors.ErrUnsupported):
		case err != nil:
			return err
		case !ok:
			fillProjected(out, outStrides, spec.Shape, t.proj, fill)
			return nil
		case info().Size == size && int64(len(data)) == part:
			a.parts.CompareAndSwap(partsUntried, partsWork)
			c, err := b.decode(data, spec.withShape([]uint64{hi - lo}), false, true)
			if err != nil {
				return err
			}
			c.Shape = spec.Shape
			gatherFrom(out, outStrides, c, lo, t.proj)
			return nil
		}
	}
	reportCtx, info := expectReport(ctx)
	data, ok, err := a.src.GetChunk(reportCtx, t.coords, ByteRange{})
	if err != nil {
		return err
	}
	if !ok {
		fillProjected(out, outStrides, spec.Shape, t.proj, fill)
		return nil
	}
	c, err := b.decode(data, spec, false, true)
	if err != nil {
		return fmt.Errorf("zarr: decoding chunk %v: %w", t.coords, err)
	}
	if tried {
		a.parts.Store(partsUseless) // as the chunk is fine
	} else if info().Size == size {
		a.parts.CompareAndSwap(partsUntried, partsWork)
	}
	gather(out, outStrides, c, t.proj)
	return nil
}

// points validates coordinate lists and transposes them into points.
func (a *Array) points(coords [][]int64) ([][]uint64, error) {
	nd := a.NDim()
	if len(coords) != nd {
		return nil, fmt.Errorf("zarr: coordinate selection has %d index lists for %d dimensions", len(coords), nd)
	}
	n := 1
	if nd == 0 {
		return nil, fmt.Errorf("zarr: coordinate selection on a 0-d array")
	}
	for _, c := range coords {
		if len(c) != 1 {
			if n != 1 && len(c) != n {
				return nil, fmt.Errorf("zarr: coordinate lists of lengths %d and %d cannot be broadcast", n, len(c))
			}
			n = len(c)
		}
	}
	if len(coords[0]) == 0 {
		n = 0
	}
	for _, c := range coords {
		if len(c) == 0 {
			n = 0
		}
	}
	points := make([][]uint64, n)
	for i := range points {
		pt := make([]uint64, nd)
		for d, c := range coords {
			v := c[0]
			if len(c) > 1 {
				v = c[i]
			}
			var err error
			if pt[d], err = wrapIndex(v, a.meta.Shape[d], d); err != nil {
				return nil, err
			}
		}
		points[i] = pt
	}
	return points, nil
}

func (a *Array) validateMask(mask *NDArray) error {
	if mask == nil || mask.DataType.Kind != KindBool || mask.DataType.Size != 1 || !slices.Equal(mask.Shape, a.meta.Shape) {
		return fmt.Errorf("zarr: mask must be a bool array of shape %v", a.meta.Shape)
	}
	if a.NDim() == 0 {
		return fmt.Errorf("zarr: coordinate selection on a 0-d array")
	}
	return mask.validate()
}

func (a *Array) maskCoords(mask *NDArray) ([][]int64, error) {
	if err := a.validateMask(mask); err != nil {
		return nil, err
	}
	coords := make([][]int64, a.NDim())
	forEachIndex(a.meta.Shape, func(i uint64, idx []uint64) bool {
		if mask.Data[i] != 0 {
			for d := range idx {
				coords[d] = append(coords[d], int64(idx[d]))
			}
		}
		return true
	})
	return coords, nil
}

// maskTasks groups selected elements by chunk while preserving their flat
// output positions. Scratch coordinates are reused across the scan.
func (a *Array) maskTasks(ctx context.Context, mask []byte) ([]chunkTask, error) {
	nd := a.NDim()
	axisStrides := stridesOf(a.meta.Shape)
	gridStrides := stridesOf(a.meta.GridShape())
	coords, local := make([]uint64, nd), make([]uint64, nd)
	byChunk := make(map[uint64]*pointProj)
	var tasks []chunkTask
	var out uint64
	for i, set := range mask {
		if i%1024 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		if set == 0 {
			continue
		}
		index := uint64(i)
		var key uint64
		for d, stride := range axisStrides {
			pos := index / stride
			index %= stride
			coords[d] = a.meta.grid.index(d, pos)
			start, _ := a.meta.grid.span(d, coords[d])
			local[d] = pos - start
			key += coords[d] * gridStrides[d]
		}
		proj := byChunk[key]
		if proj == nil {
			proj = &pointProj{nd: nd}
			byChunk[key] = proj
			tasks = append(tasks, chunkTask{coords: slices.Clone(coords), proj: proj})
		}
		proj.coords = append(proj.coords, local...)
		proj.out = append(proj.out, out)
		out++
	}
	slices.SortFunc(tasks, func(a, b chunkTask) int { return slices.Compare(a.coords, b.coords) })
	return tasks, nil
}

// blockSelection converts a selection over the chunk grid to one over
// the array, with zarr-python's rules (BlockIndexer): block indices wrap
// once, slices become element ranges with Python slice semantics, and a
// range must start inside the array.
func (a *Array) blockSelection(sel []DimSelector) ([]DimSelector, error) {
	grid := a.meta.GridShape()
	nd := len(grid)
	var expanded []DimSelector
	ell := false
	for i, s := range sel {
		if _, ok := s.(ellipsisSelector); ok {
			if ell {
				return nil, fmt.Errorf("zarr: more than one Ellipsis in a selection")
			}
			ell = true
			fill := nd - (len(sel) - 1)
			if fill < 0 {
				return nil, fmt.Errorf("zarr: block selection has too many items")
			}
			expanded = append(expanded, sel[:i]...)
			for range fill {
				expanded = append(expanded, All())
			}
			expanded = append(expanded, sel[i+1:]...)
		}
	}
	if !ell {
		expanded = slices.Clone(sel)
	}
	if len(expanded) > nd {
		return nil, fmt.Errorf("zarr: block selection has %d items for %d dimensions", len(expanded), nd)
	}
	out := make([]DimSelector, nd)
	for d := 0; d < nd; d++ {
		nc, dimLen := int64(grid[d]), int64(a.meta.Shape[d])
		var s DimSelector = All()
		if d < len(expanded) {
			s = expanded[d]
		}
		var start, stop int64
		switch x := s.(type) {
		case IndexSelector:
			i := int64(x)
			if i < 0 {
				i += nc
			}
			if i < 0 || i >= nc {
				return nil, fmt.Errorf("zarr: block index %d out of bounds for dimension %d with %d chunk(s)", int64(x), d, nc)
			}
			cs, size := a.meta.grid.span(d, uint64(i))
			start, stop = int64(cs), int64(cs+size)
		case SliceSelector:
			if x.Step != 1 {
				return nil, fmt.Errorf("zarr: block selections only support step 1")
			}
			lo, hi := x.Start, x.Stop
			if hi == End {
				hi = nc
			}
			if lo < 0 {
				lo += nc
			}
			if hi < 0 {
				hi += nc
			}
			start, stop = a.blockOffset(d, lo, nc, dimLen), a.blockOffset(d, hi, nc, dimLen)
		default:
			return nil, fmt.Errorf("zarr: block selections take Index or Slice selectors, not %T", s)
		}
		if start >= dimLen || start < 0 {
			return nil, &BoundsError{Index: start, Dim: d, Length: uint64(dimLen)}
		}
		out[d] = SliceSelector{start, stop, 1}
	}
	return out, nil
}

// blockOffset is the element offset of block i (zarr-python's
// chunk_offset, used even for out-of-range or negative i).
func (a *Array) blockOffset(d int, i, nc, dimLen int64) int64 {
	if i >= nc {
		return dimLen
	}
	switch g := a.meta.grid.(type) {
	case regularGrid:
		return i * int64(g[d])
	case *rectilinearGrid:
		if g.step[d] > 0 {
			return i * int64(g.step[d])
		}
		// Explicit edges are a varying dimension even when uniform
		// (zarr-python 3.4.1; earlier releases read them as a fixed size).
		if i <= 0 {
			return 0
		}
		return int64(g.starts[d][i])
	}
	return 0
}

// ---------------------------------------------------------------------------
// Bounded parallelism

// pool runs tasks with bounded concurrency and remembers the first error.
// The first failure cancels the pool's context, stopping pending tasks.
type pool struct {
	parent context.Context
	ctx    context.Context
	cancel context.CancelFunc
	tasks  chan func() error
	left   int
	wg     sync.WaitGroup
	once   sync.Once
	err    error
}

func newPool(parent context.Context, n int) *pool {
	ctx, cancel := context.WithCancel(parent)
	return &pool{parent: parent, ctx: ctx, cancel: cancel, tasks: make(chan func() error), left: max(n, 1)}
}

// do hands a task to an idle worker, starting one if needed and within the
// limit. The producer waits when all workers are busy.
func (p *pool) do(task func() error) bool {
	if p.ctx.Err() != nil {
		return false
	}
	select {
	case p.tasks <- task:
		return true
	default:
	}
	if p.left > 0 {
		p.left--
		p.wg.Add(1)
		go p.work()
	}
	select {
	case p.tasks <- task:
		return true
	case <-p.ctx.Done():
		return false
	}
}

func (p *pool) work() {
	defer p.wg.Done()
	defer catch(p.fail)
	for task := range p.tasks {
		if p.ctx.Err() != nil {
			return
		}
		if err := task(); err != nil {
			p.fail(err)
			return
		}
	}
}

// catch, when deferred, turns a panic into an error for fail. In a goroutine
// it would take down the whole program (in a Worker: the isolate serving every
// in-flight request).
func catch(fail func(error)) {
	if r := recover(); r != nil {
		fail(fmt.Errorf("zarr: panic while processing a chunk: %v", r))
	}
}

func (p *pool) fail(err error) {
	p.once.Do(func() {
		p.err = err
		p.cancel()
	})
}

// wait returns the first error, or the caller's context's: once that is
// done, tasks are skipped, and callers stop adding them.
func (p *pool) wait() error {
	close(p.tasks)
	p.wg.Wait()
	p.cancel()
	if p.err == nil {
		return p.parent.Err()
	}
	return p.err
}

// limiter bounds how much work of one kind is in progress across nested
// pools: store calls, or the coding of inner chunks. Whoever holds a place in
// it works, and never waits for a pool or for another place, so nested pools
// cannot deadlock on it.
type limiter chan struct{}

func (a *Array) newLimiter() limiter { return make(limiter, max(a.concurrency, 1)) }

// take waits for a place, which the caller has to give back.
func (l limiter) take(ctx context.Context) error {
	select {
	case l <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (l limiter) giveBack() { <-l }

// source returns src, waiting for the limiter before each call.
func (l limiter) source(src byteSource) byteSource {
	return func(ctx context.Context, r ByteRange) ([]byte, bool, error) {
		if err := l.take(ctx); err != nil {
			return nil, false, err
		}
		defer l.giveBack()
		return src(ctx, r)
	}
}

// each does what a loop over the tasks 0 to n-1 does, in this goroutine and in
// as many others as find a place in l (none if l is nil). The error it returns
// is the one at which the loop would stop: tasks start in order, and none
// starts after a failure.
func (l limiter) each(ctx context.Context, n int, task func(i int) error) error {
	if l == nil {
		l = make(limiter, 1)
	}
	if err := l.take(ctx); err != nil {
		return err
	}
	var (
		started atomic.Int64
		others  sync.WaitGroup
		mu      sync.Mutex
		first   = n // the first task that failed, and its error
		failed  error
		work    func()
	)
	work = func() {
		defer l.giveBack()
		i := 0
		fail := func(err error) {
			started.Store(int64(n))
			mu.Lock()
			defer mu.Unlock()
			if i < first {
				first, failed = i, err
			}
		}
		defer catch(fail)
		for ctx.Err() == nil {
			if i = int(started.Add(1)) - 1; i >= n {
				return
			}
			if i < n-1 {
				select {
				case l <- struct{}{}:
					others.Go(work)
				default: // the limit is reached
				}
			}
			if err := task(i); err != nil {
				fail(err)
				return
			}
		}
	}
	work()
	others.Wait()
	if failed == nil {
		return ctx.Err()
	}
	return failed
}

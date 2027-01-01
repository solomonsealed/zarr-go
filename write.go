package zarr

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"math/bits"
	"slices"
	"strings"
)

// Set writes data to an orthogonal selection (see Get). data must have
// the selection's shape (without the dimensions Index selectors drop), or
// a shape that broadcasts to it, such as a single element. Chunks only
// partly covered are read, updated and rewritten; chunks that end up
// holding only the fill value are deleted unless Options.WriteEmptyChunks
// is set, as zarr-python does. For sharded arrays only the inner chunks
// the selection touches are decoded and re-encoded.
func (a *Array) Set(ctx context.Context, data *NDArray, sel ...DimSelector) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	ds, err := normalizeSelection(sel, a.meta.Shape)
	if err != nil {
		return err
	}
	full := make([]uint64, len(ds))
	var squeezed []uint64
	for d, s := range ds {
		full[d] = s.len()
		if !s.squeeze {
			squeezed = append(squeezed, s.len())
		}
	}
	if err := a.validateWriteData(data); err != nil {
		return err
	}
	var strides []uint64
	if slices.Equal(data.Shape, full) {
		strides = stridesOf(full)
	} else {
		strides, err = broadcastStrides(data, squeezed)
		if err != nil {
			return err
		}
		if len(ds) != len(squeezed) {
			expanded := make([]uint64, len(ds))
			i := 0
			for d, s := range ds {
				if !s.squeeze {
					expanded[d] = strides[i]
					i++
				}
			}
			strides = expanded
		}
	}
	return a.writeTasks(ctx, orthoTasks(ctx, a.meta.grid, ds), data, strides)
}

// Write stores data at the region starting at start (data.Shape is the
// region's extent).
func (a *Array) Write(ctx context.Context, start []uint64, data *NDArray) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if data == nil {
		return fmt.Errorf("zarr: no data to write")
	}
	sel, err := a.regionSelection(start, data.Shape)
	if err != nil {
		return err
	}
	return a.Set(ctx, data, sel...)
}

// SetCoordinates writes individual points (see GetCoordinates). data is
// 1-D with one value per point, or a single value. With repeated points
// the last value wins.
func (a *Array) SetCoordinates(ctx context.Context, data *NDArray, coords ...[]int64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	points, err := a.points(coords)
	if err != nil {
		return err
	}
	n := uint64(len(points) / a.NDim())
	if err := a.validateWriteData(data); err != nil {
		return err
	}
	strides, err := broadcastStrides(data, []uint64{n})
	if err != nil {
		return err
	}
	return a.writeTasks(ctx, slices.Values(pointTasks(a.meta.grid, a.NDim(), points, nil)), data, strides)
}

// SetMask writes the elements where mask is true (see GetMask).
func (a *Array) SetMask(ctx context.Context, data *NDArray, mask *NDArray) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := a.validateMask(mask); err != nil {
		return err
	}
	if err := a.validateWriteData(data); err != nil {
		return err
	}
	n := uint64(len(mask.Data) - bytes.Count(mask.Data, []byte{0}))
	strides, err := broadcastStrides(data, []uint64{n})
	if err != nil {
		return err
	}
	tasks, err := a.maskTasks(ctx, mask.Data)
	if err != nil {
		return err
	}
	return a.writeTasks(ctx, slices.Values(tasks), data, strides)
}

// SetBlocks writes whole chunks selected by chunk index (see GetBlocks).
func (a *Array) SetBlocks(ctx context.Context, data *NDArray, sel ...DimSelector) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s, err := a.blockSelection(sel)
	if err != nil {
		return err
	}
	return a.Set(ctx, data, s...)
}

func (a *Array) validateWriteData(data *NDArray) error {
	if data == nil {
		return fmt.Errorf("zarr: no data to write")
	}
	if !data.DataType.Equal(a.meta.DataType) {
		return fmt.Errorf("zarr: writing %s data to a %s array", data.DataType.Name, a.meta.DataType.Name)
	}
	return data.validate()
}

// broadcastStrides maps output coordinates back to the caller's data.
// A stride of zero reuses one source position along that dimension.
func broadcastStrides(data *NDArray, shape []uint64) ([]uint64, error) {
	if slices.Equal(data.Shape, shape) {
		return stridesOf(shape), nil
	}
	if !canAllocate(shape, data.DataType) {
		return nil, fmt.Errorf("zarr: selection of shape %v is too large", shape)
	}
	if len(data.Shape) > len(shape) {
		return nil, fmt.Errorf("zarr: data of shape %v does not match selection of shape %v", data.Shape, shape)
	}
	off := len(shape) - len(data.Shape)
	src := stridesOf(data.Shape)
	strides := make([]uint64, len(shape)) // 0 for broadcast dimensions
	for d := range data.Shape {
		switch data.Shape[d] {
		case shape[off+d]:
			strides[off+d] = src[d]
		case 1:
		default:
			return nil, fmt.Errorf("zarr: data of shape %v cannot be broadcast to selection of shape %v", data.Shape, shape)
		}
	}
	return strides, nil
}

// writeTasks applies a write chunk by chunk.
func (a *Array) writeTasks(ctx context.Context, tasks iter.Seq[chunkTask], data *NDArray, dataStrides []uint64) error {
	w, err := a.chunkWriter()
	if err != nil {
		return err
	}
	var p *pool
	coding := a.newLimiter() // for the inner chunks of all shards
	for t := range tasks {
		if p == nil {
			if err := a.storeRepair(ctx); err != nil {
				return err
			}
			p = newPool(ctx, a.concurrency)
		}
		if !p.do(func() error { return a.writeChunk(p.ctx, w, t, data, dataStrides, coding) }) {
			break
		}
	}
	if p == nil {
		return ctx.Err()
	}
	return p.wait()
}

// storeRepair stores the repaired metadata of an array read from a stored
// document whose repair moves chunks (see Metadata.RepairPending), before
// chunks are written under it, as zarr-python does. The stored document is
// read again, since another writer may have replaced or deleted it: if it
// is gone, or describes chunks that the array would write differently (see
// sameChunks), the write fails and nothing is stored; if it needs no
// repair, it is kept. The check narrows the race with other writers but
// does not close it: one can still replace the document between the check
// and the chunks written after it.
func (a *Array) storeRepair(ctx context.Context) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.meta.stored == nil {
		return nil
	}
	ws, ok := a.store.(WritableStore)
	if !ok {
		return nil // NewArray: the caller stores the metadata
	}
	names := []string{"zarr.json"}
	if a.meta.ZarrFormat == 2 {
		names = []string{".zarray", ".zattrs"}
	}
	stored := map[string][]byte{}
	for _, n := range names {
		b, ok, err := a.store.Get(ctx, joinKey(a.path, n), ByteRange{})
		if err != nil {
			return err
		}
		if ok {
			stored[n] = b
		}
	}
	doc, ok := stored[names[0]]
	if !ok {
		return fmt.Errorf("%w: array %q: its metadata was deleted after the array was opened (nothing was stored)", ErrNotFound, a.path)
	}
	var cur *Metadata
	var err error
	opts := &Options{MaxElementBytes: a.maxElementBytes}
	if a.meta.ZarrFormat == 2 {
		cur, err = ParseMetadataV2WithOptions(doc, stored[".zattrs"], opts)
	} else {
		cur, err = parseV3Metadata(doc, opts)
	}
	if err != nil {
		return fmt.Errorf("zarr: array %q: %w", a.path, err)
	}
	if !sameChunks(cur, a.meta) {
		return fmt.Errorf("zarr: array %q: the metadata stored has changed since the array was opened; reopen the array to write to it (nothing was stored)", a.path)
	}
	if cur.stored != nil {
		docs, err := cur.documents()
		if err != nil {
			return err
		}
		for n, b := range docs {
			if old, ok := stored[n]; ok && sameJSON(old, b) {
				delete(docs, n)
			}
		}
		if err := setDocs(ctx, ws, a.path, docs); err != nil {
			return err
		}
	}
	a.meta.stored = nil
	return nil
}

// sameChunks reports whether the arrays a and b describe keep the same
// chunks under the same keys, encoded the same way, so that chunks written
// for one read back unchanged through the other: whether they agree in
// shape, data type (and the byte order of a Zarr v2 dtype), chunk grid,
// chunk key encoding, fill value and codecs (Zarr v2's order, filters and
// compressor). Attributes, dimension names and extra fields may differ.
func sameChunks(a, b *Metadata) bool {
	bigEndian := func(m *Metadata) bool { return m.BigEndian && len(m.DataType.swapUnits()) > 0 }
	grid := func(m *Metadata) string {
		g, _ := marshalPython(m.grid.json(), -1)
		return string(g)
	}
	compressor := func(m *Metadata) []CodecSpec {
		if m.Compressor == nil {
			return nil
		}
		return []CodecSpec{*m.Compressor}
	}
	ka, kb := a.ChunkKeyEncoding, b.ChunkKeyEncoding
	return slices.Equal(a.Shape, b.Shape) &&
		a.DataType.Equal(b.DataType) && bigEndian(a) == bigEndian(b) &&
		grid(a) == grid(b) &&
		ka.Name == kb.Name && ka.separator() == kb.separator() && ka.Template == kb.Template &&
		bytes.Equal(a.fill.fixed, b.fill.fixed) && a.fill.str == b.fill.str &&
		sameCodecs(a.Codecs, b.Codecs) &&
		a.Order == b.Order && sameCodecs(a.Filters, b.Filters) && sameCodecs(compressor(a), compressor(b))
}

// sameCodecs reports whether two codec chains list the same codecs,
// configured alike: configurations are compared as JSON values whatever
// their key order, and an empty one is the same as none.
func sameCodecs(x, y []CodecSpec) bool {
	config := func(raw json.RawMessage) string {
		if len(raw) == 0 || string(raw) == "null" {
			return "{}"
		}
		v, err := parseOrdered(raw)
		if err != nil {
			return string(raw)
		}
		b, err := marshalPython(unordered(v), -1)
		if err != nil {
			return string(raw)
		}
		return string(b)
	}
	return slices.EqualFunc(x, y, func(c, d CodecSpec) bool {
		return c.Name == d.Name && config(c.Configuration) == config(d.Configuration)
	})
}

// unordered returns v, as parseOrdered decodes it, with its objects as
// maps, which marshalPython writes with sorted keys.
func unordered(v any) any {
	switch x := v.(type) {
	case jsonObject:
		m := make(map[string]any, len(x))
		for _, e := range x {
			m[e.Key] = unordered(e.Value)
		}
		return m
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = unordered(e)
		}
		return out
	}
	return v
}

// sameJSON reports whether two JSON documents hold the same value, as
// Python's json reads and writes it.
func sameJSON(a, b []byte) bool {
	x, errX := parseOrdered(a)
	y, errY := parseOrdered(b)
	if errX != nil || errY != nil {
		return false
	}
	ax, errX := marshalPython(x, -1)
	by, errY := marshalPython(y, -1)
	return errX == nil && errY == nil && bytes.Equal(ax, by)
}

func (a *Array) writeChunk(ctx context.Context, w ChunkWriter, t chunkTask, data *NDArray, dataStrides []uint64, coding limiter) error {
	cStart, spec := a.chunkSpec(t.coords)
	if sc := a.pipe.sharding(); sc != nil {
		// A write covering every inner chunk needs no read (edge shards
		// never qualify: their out-of-bounds inner chunks are not covered).
		var existing []byte
		if !t.proj.covers(spec.Shape) {
			raw, ok, err := w.GetChunk(ctx, t.coords, ByteRange{})
			if err != nil {
				return err
			}
			if ok {
				existing = raw
				if existing == nil {
					existing = []byte{} // stored but empty: truncated, not missing
				}
			}
		}
		shard, err := sc.writePartial(ctx, existing, spec, t.proj, data, dataStrides, coding)
		if err != nil {
			return fmt.Errorf("zarr: writing shard %v: %w", t.coords, err)
		}
		if shard == nil {
			return w.DeleteChunk(ctx, t.coords)
		}
		return w.SetChunk(ctx, t.coords, shard)
	}
	// Covered means the write replaces the chunk's in-bounds part.
	inBounds := make([]uint64, len(cStart))
	for d := range cStart {
		inBounds[d] = min(spec.Shape[d], a.meta.Shape[d]-cStart[d])
	}
	var chunk *NDArray
	if t.proj.covers(inBounds) {
		chunk = newFilled(spec.Shape, a.meta.DataType, a.meta.fill)
	} else {
		raw, ok, err := w.GetChunk(ctx, t.coords, ByteRange{})
		if err != nil {
			return err
		}
		if !ok {
			chunk = newFilled(spec.Shape, a.meta.DataType, a.meta.fill)
		} else if chunk, err = a.pipe.decodeChunk(ctx, raw, spec, false, coding); err != nil {
			return fmt.Errorf("zarr: decoding chunk %v: %w", t.coords, err)
		}
	}
	scatter(chunk, data, dataStrides, t.proj)
	if !a.writeEmpty && isFill(chunk, a.meta.fill) {
		// Delete even a chunk that was never written, as zarr-python does
		// (versioned stores like Icechunk record the deletion).
		return w.DeleteChunk(ctx, t.coords)
	}
	enc, err := a.pipe.encodeChunk(ctx, chunk, spec, coding)
	if err != nil {
		return fmt.Errorf("zarr: encoding chunk %v: %w", t.coords, err)
	}
	if enc == nil {
		// A shard whose inner chunks all hold the fill value once encoded
		// (codecs before sharding can make them so), and decode to it.
		return w.DeleteChunk(ctx, t.coords)
	}
	return w.SetChunk(ctx, t.coords, enc)
}

// isFill reports whether every element equals the fill value, by
// zarr-python's rules: a float fill of ±0 compares bit patterns (so -0.0
// differs from 0.0), other float and complex fills compare numerically
// with every NaN equal to a NaN fill whatever its payload or sign (so a
// chunk of other NaNs reads back as the fill), structs compare field
// values with NaN never equal, and everything else compares bytes.
func isFill(n *NDArray, fill fillValue) bool {
	if n.Strings != nil || n.DataType.Variable() {
		for _, s := range n.Strings {
			if s != fill.str {
				return false
			}
		}
		return true
	}
	es := len(fill.fixed)
	if es == 0 || len(n.Data) < es {
		return true
	}
	// If the first element is the fill value and each one has the bytes of the
	// one before it, all of them are. This compares many elements at a time.
	data := n.Data[:len(n.Data)/es*es]
	if n.DataType.Kind != KindStruct && bytes.Equal(data[:es], fill.fixed) && bytes.Equal(data[es:], data[:len(data)-es]) {
		return true
	}
	eq := elementEqual(n.DataType, fill.fixed)
	for i := 0; i+es <= len(n.Data); i += es {
		if !eq(n.Data[i : i+es]) {
			return false
		}
	}
	return true
}

// elementEqual returns a predicate comparing one element to fill.
func elementEqual(dt DataType, fill []byte) func([]byte) bool {
	switch dt.Kind {
	case KindFloat:
		f := floatAt(dt, fill)
		if f == 0 {
			return func(b []byte) bool { return bytes.Equal(b, fill) }
		}
		return func(b []byte) bool {
			if bytes.Equal(b, fill) {
				return true
			}
			v := floatAt(dt, b)
			return v == f || (math.IsNaN(v) && math.IsNaN(f))
		}
	case KindComplex:
		h := dt.Size / 2
		fr, fi := floatAt(dt, fill), floatAt(dt, fill[h:])
		fnan := math.IsNaN(fr) || math.IsNaN(fi)
		return func(b []byte) bool {
			if bytes.Equal(b, fill) {
				return true
			}
			r, i := floatAt(dt, b), floatAt(dt, b[h:])
			if math.IsNaN(r) || math.IsNaN(i) {
				return fnan
			}
			return r == fr && i == fi
		}
	case KindStruct:
		eqs := make([]func([]byte) bool, len(dt.Fields))
		for k, f := range dt.Fields {
			eqs[k] = structFieldEqual(f.Type, fill[f.Offset:f.Offset+f.Type.Size])
		}
		return func(b []byte) bool {
			for k, f := range dt.Fields {
				if !eqs[k](b[f.Offset : f.Offset+f.Type.Size]) {
					return false
				}
			}
			return true
		}
	}
	return func(b []byte) bool { return bytes.Equal(b, fill) }
}

// structFieldEqual compares struct fields as numpy's structured equality
// does: numerically, NaN never equal.
func structFieldEqual(dt DataType, fill []byte) func([]byte) bool {
	switch dt.Kind {
	case KindFloat:
		f := floatAt(dt, fill)
		return func(b []byte) bool { return floatAt(dt, b) == f }
	case KindComplex:
		h := dt.Size / 2
		fr, fi := floatAt(dt, fill), floatAt(dt, fill[h:])
		return func(b []byte) bool { return floatAt(dt, b) == fr && floatAt(dt, b[h:]) == fi }
	case KindStruct:
		return elementEqual(dt, fill)
	}
	return func(b []byte) bool { return bytes.Equal(b, fill) }
}

// ---------------------------------------------------------------------------
// Resizing

// maxResizeDeletes is the most chunks Resize deletes by their
// coordinates. Beyond it, Resize lists the array's keys and deletes the
// stored chunks outside the new shape, so that a sparse array over a huge
// grid shrinks without visiting every chunk position.
const maxResizeDeletes = 1 << 20

// countOutside returns how many chunks of oldGrid lie outside newGrid
// (those forEachOutside visits); ok is false if the count overflows.
func countOutside(oldGrid, newGrid []uint64) (n uint64, ok bool) {
	for d := range oldGrid {
		if newGrid[d] >= oldGrid[d] {
			continue
		}
		box := slices.Clone(oldGrid)
		for j := range d {
			box[j] = min(box[j], newGrid[j])
		}
		box[d] -= newGrid[d]
		m, ok := countElements(box)
		if !ok {
			return 0, false
		}
		var carry uint64
		if n, carry = bits.Add64(n, m, 0); carry != 0 {
			return 0, false
		}
	}
	return n, true
}

// chunksOutside returns the chunks Resize deletes when the grid shrinks
// from oldGrid to newGrid: each chunk outside newGrid, or, when there are
// more than maxResizeDeletes of them, the stored ones, found by listing.
// A store that cannot list is then refused before anything is deleted.
func (a *Array) chunksOutside(ctx context.Context, oldGrid, newGrid []uint64) (iter.Seq[[]uint64], error) {
	if n, ok := countOutside(oldGrid, newGrid); ok && n <= maxResizeDeletes {
		return func(yield func([]uint64) bool) { forEachOutside(oldGrid, newGrid, yield) }, nil
	}
	ls, ok := a.store.(ListableStore)
	if !ok {
		return nil, fmt.Errorf("zarr: resizing grid %v to %v deletes more than %d chunks, which needs a store that can list the stored ones", oldGrid, newGrid, maxResizeDeletes)
	}
	prefix := a.path
	if prefix != "" {
		prefix += "/"
	}
	keys, err := ls.List(ctx, prefix)
	if err != nil {
		return nil, err
	}
	var stored [][]uint64
	for _, k := range keys {
		c, ok := a.meta.ChunkKeyEncoding.Parse(strings.TrimPrefix(k, prefix), len(newGrid))
		if ok && outsideGrid(c, newGrid) {
			stored = append(stored, c)
		}
	}
	return slices.Values(stored), nil
}

// outsideGrid reports whether chunk c lies outside grid.
func outsideGrid(c, grid []uint64) bool {
	for d := range c {
		if c[d] >= grid[d] {
			return true
		}
	}
	return false
}

// forEachOutside calls fn with each chunk of oldGrid that lies outside
// newGrid, once, visiting only those (as zarr-python 3.4.2 does): for
// each axis that shrinks, the chunks beyond its new end that are inside
// the new grid along the axes before it. It stops when fn returns false.
func forEachOutside(oldGrid, newGrid []uint64, fn func(coords []uint64) bool) {
	for d := range oldGrid {
		if newGrid[d] >= oldGrid[d] {
			continue
		}
		box := slices.Clone(oldGrid)
		for j := range d {
			box[j] = min(box[j], newGrid[j])
		}
		box[d] -= newGrid[d]
		more := true
		forEachIndex(box, func(_ uint64, c []uint64) bool {
			coords := slices.Clone(c)
			coords[d] += newGrid[d]
			more = fn(coords)
			return more
		})
		if !more {
			return
		}
	}
}

// Resize changes the array's shape. Chunks that lie wholly outside the
// new shape are deleted; chunks straddling the new edge keep their data,
// as in zarr-python. When more than 2^20 chunk positions lie outside, as
// when a sparse array over a huge grid shrinks, Resize lists the store
// and deletes the chunks stored there instead of visiting each position,
// so the store must then be listable. The array must have been opened
// from a writable store (for arrays from NewArray, update the metadata
// yourself). A shape the array could not be opened with is refused, and
// so is a shrink that cannot be carried out, before anything changes.
func (a *Array) Resize(ctx context.Context, shape []uint64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(shape) != a.NDim() {
		return fmt.Errorf("zarr: cannot resize %d dimensions to %v", a.NDim(), shape)
	}
	if err := checkShape(shape); err != nil {
		return err
	}
	ws, ok := a.store.(WritableStore)
	if !ok {
		return fmt.Errorf("%w: resizing needs a writable store", ErrReadOnly)
	}
	w, err := a.chunkWriter()
	if err != nil {
		return err
	}
	oldGrid := a.meta.GridShape()
	newMeta := *a.meta
	newMeta.doc = slices.Clone(a.meta.doc)
	newMeta.setShape(shape)
	newGrid := newMeta.GridShape()
	// Encoded before any chunk is deleted, as zarr-python does: metadata
	// that cannot be stored then fails with the store untouched. So does
	// metadata the array could not be opened with.
	docs, err := newMeta.documents()
	if err != nil {
		return err
	}
	if err := newMeta.checkResized(); err != nil {
		return fmt.Errorf("zarr: cannot resize to %v: %w", shape, err)
	}
	outside, err := a.chunksOutside(ctx, oldGrid, newGrid)
	if err != nil {
		return err
	}
	p := newPool(ctx, a.concurrency)
	for c := range outside {
		if !p.do(func() error { return w.DeleteChunk(p.ctx, c) }) {
			break // a failed deletion cancels the rest
		}
	}
	if err := p.wait(); err != nil {
		return err
	}
	if err := setDocs(ctx, ws, a.path, docs); err != nil {
		return err
	}
	newMeta.stored = nil // the repair, if any, is stored
	*a.meta = newMeta
	return nil
}

// Append grows the array along axis and writes data at the end, as
// zarr-python's Array.append does. Data that cannot be written (another
// data type, an incompatible shape, a length past the largest shape) is
// refused before the array grows. If writing fails once it has grown, the
// array keeps its new length, with fill values where data was not
// written: reopen it and check its shape before appending again.
func (a *Array) Append(ctx context.Context, data *NDArray, axis int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if data == nil {
		return fmt.Errorf("zarr: no data to write")
	}
	shape := a.Shape()
	if axis < 0 {
		axis += len(shape)
	}
	if axis < 0 || axis >= len(shape) || len(data.Shape) != len(shape) {
		return fmt.Errorf("zarr: cannot append data of shape %v along axis %d to shape %v", data.Shape, axis, shape)
	}
	for d := range shape {
		if d != axis && data.Shape[d] != shape[d] {
			return fmt.Errorf("zarr: shape of data to append %v is not compatible with the array's %v", data.Shape, shape)
		}
	}
	if err := a.validateWriteData(data); err != nil {
		return err
	}
	start := make([]uint64, len(shape))
	start[axis] = shape[axis]
	shape[axis] += data.Shape[axis]
	if shape[axis] < start[axis] {
		return fmt.Errorf("zarr: appending %d elements to length %d overflows", data.Shape[axis], start[axis])
	}
	if err := a.Resize(ctx, shape); err != nil {
		return err
	}
	return a.Write(ctx, start, data)
}

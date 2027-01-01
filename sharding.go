package zarr

import (
	"bytes"
	"container/list"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"sort"
	"sync"
)

// shardingCodec implements the sharding_indexed array-to-bytes codec: a
// shard holds a grid of inner chunks, each encoded with the inner codecs,
// plus an index of (offset, nbytes) pairs at its start or end.
type shardingCodec struct {
	inner        []uint64
	innerPipe    *pipeline
	indexPipe    *pipeline
	indexAtStart bool
	elem         ChunkSpec // data type and fill value of the shard's elements
	// writeEmpty keeps inner chunks that hold only the fill value.
	writeEmpty bool
}

func init() {
	RegisterCodec("sharding_indexed", func(cfg json.RawMessage, in ChunkSpec) (any, error) {
		return newShardingCodec(cfg, in)
	})
}

var indexType = DataType{Name: "uint64", Kind: KindUint, Size: 8}

func newShardingCodec(raw json.RawMessage, in ChunkSpec) (*shardingCodec, error) {
	var cfg struct {
		ChunkShape    []uint64    `json:"chunk_shape"`
		Codecs        []CodecSpec `json:"codecs"`
		IndexCodecs   []CodecSpec `json:"index_codecs"`
		IndexLocation string      `json:"index_location"`
	}
	if err := unmarshalPython(raw, &cfg); err != nil {
		return nil, fmt.Errorf("zarr: sharding_indexed: %w", err)
	}
	if len(cfg.ChunkShape) != len(in.Shape) && in.Shape != nil {
		return nil, fmt.Errorf("zarr: sharding_indexed chunk_shape %v does not match %d dimensions", cfg.ChunkShape, len(in.Shape))
	}
	for i, c := range cfg.ChunkShape {
		if c == 0 {
			return nil, fmt.Errorf("zarr: sharding_indexed chunk_shape contains 0")
		}
		if in.Shape != nil && in.Shape[i]%c != 0 {
			return nil, fmt.Errorf("zarr: shard shape %v is not a multiple of inner chunk shape %v", in.Shape, cfg.ChunkShape)
		}
	}
	if in.Shape != nil {
		grid := make([]uint64, len(in.Shape))
		for i := range grid {
			grid[i] = in.Shape[i] / cfg.ChunkShape[i]
		}
		if !fitsInMemory(append(grid, 2), indexType) {
			return nil, fmt.Errorf("zarr: shards of %v inner chunks are too large", grid)
		}
	}
	switch cfg.IndexLocation {
	case "", "end", "start":
	default:
		return nil, fmt.Errorf("zarr: invalid sharding index_location %q", cfg.IndexLocation)
	}
	s := &shardingCodec{inner: cfg.ChunkShape, indexAtStart: cfg.IndexLocation == "start", elem: in}
	var err error
	innerSpec := in.withShape(cfg.ChunkShape)
	if s.innerPipe, err = buildPipeline(cfg.Codecs, innerSpec, false); err != nil {
		return nil, fmt.Errorf("zarr: sharding_indexed inner codecs: %w", err)
	}
	if cfg.IndexCodecs == nil {
		cfg.IndexCodecs = []CodecSpec{{Name: "bytes", Configuration: json.RawMessage(`{"endian":"little"}`)}, {Name: "crc32c"}}
	}
	idxSpec := ChunkSpec{Shape: append(slices.Clone(cfg.ChunkShape), 2), DataType: indexType, FillValue: fillValue{fixed: make([]byte, 8)}.ndarray(indexType)}
	if s.indexPipe, err = buildPipeline(cfg.IndexCodecs, idxSpec, false); err != nil {
		return nil, fmt.Errorf("zarr: sharding_indexed index codecs: %w", err)
	}
	if _, ok := s.indexPipe.encodedSize(idxSpec); !ok {
		return nil, fmt.Errorf("%w: sharding index codecs without a fixed encoded size (%s)", ErrUnsupported, s.indexPipe)
	}
	return s, nil
}

// gridShape returns the number of inner chunks per dimension of a shard.
func (s *shardingCodec) gridShape(shard []uint64) ([]uint64, error) {
	if len(shard) != len(s.inner) {
		return nil, fmt.Errorf("zarr: shard has %d dimensions, inner chunk_shape has %d", len(shard), len(s.inner))
	}
	g := make([]uint64, len(shard))
	for i := range shard {
		if shard[i]%s.inner[i] != 0 {
			return nil, fmt.Errorf("zarr: shard shape %v is not a multiple of inner chunk shape %v", shard, s.inner)
		}
		g[i] = shard[i] / s.inner[i]
	}
	return g, nil
}

func (s *shardingCodec) indexSpec(grid []uint64) ChunkSpec {
	return ChunkSpec{Shape: append(slices.Clone(grid), 2), DataType: indexType, FillValue: fillValue{fixed: make([]byte, 8)}.ndarray(indexType)}
}

func (s *shardingCodec) indexSize(grid []uint64) int64 {
	n, _ := s.indexPipe.encodedSize(s.indexSpec(grid))
	return int64(n)
}

// fullSize returns the size of a shard described by in that holds every
// inner chunk, none of which its codecs could make smaller, and no unused
// space. It is negative if it is not known.
func (s *shardingCodec) fullSize(in ChunkSpec) (int, error) {
	grid, err := s.gridShape(in.Shape)
	if err != nil {
		return 0, err
	}
	specs, err := s.innerPipe.resolve(in.withShape(s.inner))
	if err != nil {
		return 0, err
	}
	n, err := s.innerPipe.maxSerialized(specs[len(specs)-1])
	if err != nil {
		return 0, err
	}
	for _, c := range s.innerPipe.bb {
		// A shard can have as many inner chunks as elements, so each gets
		// less than 64 KiB for a compressor's framing. The most that one
		// adds to a few bytes is 90 (xz with four filters and SHA-256).
		n = maxEncoded(c, n, 256)
	}
	index, count := s.indexSize(grid), numElements(grid)
	const most = math.MaxInt / 4 // for each of the two, so that twice their sum fits
	if n < 0 || index > most || count > uint64(most/max(n, 1)) {
		return -1, nil
	}
	return int(index) + int(count)*n, nil
}

// shardIndex holds the decoded (offset, nbytes) pairs; missing chunks are
// marked with offset = nbytes = 2^64-1.
type shardIndex []uint64

func (ix shardIndex) entry(i uint64) (off, n uint64, ok bool) {
	off, n = ix[2*i], ix[2*i+1]
	return off, n, !(off == math.MaxUint64 && n == math.MaxUint64)
}

// innerNeed is an inner chunk to read: the bytes [off, off+n) of the shard.
type innerNeed struct {
	proj   projection
	off, n uint64
}

// locate returns the inner chunks of tasks that ix has, and the parts to read
// of those that it lacks.
func (ix shardIndex) locate(tasks []innerTask) (needs []innerNeed, missing []projection, err error) {
	if ix == nil {
		return nil, nil, nil
	}
	for _, t := range tasks {
		off, n, ok := ix.entry(t.linear)
		if !ok {
			missing = append(missing, t.proj)
			continue
		}
		if off > math.MaxInt64 || n > math.MaxInt64-off {
			return nil, nil, fmt.Errorf("zarr: shard index entry out of range")
		}
		needs = append(needs, innerNeed{t.proj, off, n})
	}
	return needs, missing, nil
}

func (s *shardingCodec) decodeIndex(ctx context.Context, raw []byte, grid []uint64) (shardIndex, error) {
	a, err := s.indexPipe.view(ctx, raw, s.indexSpec(grid))
	if err != nil {
		return nil, fmt.Errorf("zarr: shard index: %w", err)
	}
	ix := make(shardIndex, len(a.Data)/8)
	for i := range ix {
		ix[i] = binary.LittleEndian.Uint64(a.Data[8*i:])
	}
	return ix, nil
}

// indexRange returns the byte range of the index in a shard.
func (s *shardingCodec) indexRange(grid []uint64) ByteRange {
	n := s.indexSize(grid)
	if s.indexAtStart {
		return ByteRange{Offset: 0, Length: n}
	}
	return ByteRange{Offset: -n}
}

// Decode decodes a complete shard.
func (s *shardingCodec) Decode(ctx context.Context, in []byte, spec ChunkSpec) (*NDArray, error) {
	return s.decode(ctx, in, spec, nil)
}

func (s *shardingCodec) decode(ctx context.Context, in []byte, spec ChunkSpec, coding limiter) (*NDArray, error) {
	out := newFilled(spec.Shape, spec.DataType, spec.fill())
	all := fullProjection(spec.Shape)
	src := bytesSource(in)
	if err := s.readPartial(ctx, src, spec, all, out, stridesOf(spec.Shape), 1, coding, nil, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// Encode writes a complete shard. Inner chunks that hold only the fill
// value are omitted unless writeEmpty is set.
func (s *shardingCodec) Encode(ctx context.Context, a *NDArray, spec ChunkSpec) ([]byte, error) {
	return s.encode(ctx, a, spec, nil)
}

func (s *shardingCodec) encode(ctx context.Context, a *NDArray, spec ChunkSpec, coding limiter) ([]byte, error) {
	grid, err := s.gridShape(spec.Shape)
	if err != nil {
		return nil, err
	}
	chunks := make([][]byte, numElements(grid))
	present := make([]bool, len(chunks))
	innerSpec := spec.withShape(s.inner)
	strides := stridesOf(grid)
	err = coding.each(ctx, len(chunks), func(i int) error {
		inner := newFilled(s.inner, spec.DataType, spec.fill())
		lo := make([]uint64, len(grid))
		for d := range grid {
			lo[d] = uint64(i) / strides[d] % grid[d] * s.inner[d]
		}
		copyBox(inner, make([]uint64, len(grid)), a, lo, s.inner)
		if !s.writeEmpty && spec.isFill(inner) {
			return nil
		}
		enc, err := s.innerPipe.encode(ctx, inner, innerSpec)
		chunks[i], present[i] = enc, true
		return err
	})
	if err != nil {
		return nil, err
	}
	return s.assemble(ctx, grid, chunks, present)
}

// assemble lays out encoded inner chunks in Morton order, as zarr-python
// does, and adds the index. It returns nil if no chunk is present.
func (s *shardingCodec) assemble(ctx context.Context, grid []uint64, chunks [][]byte, present []bool) ([]byte, error) {
	n := len(chunks)
	index := make([]byte, 16*n)
	idxSize := int(s.indexSize(grid))
	if !slices.Contains(present, true) {
		return nil, nil
	}
	size := idxSize
	for i, c := range chunks {
		if present[i] {
			size += len(c)
		}
	}
	// The size is known, so the shard is allocated once.
	shard := make([]byte, 0, size)
	if s.indexAtStart {
		shard = shard[:idxSize]
	}
	strides := stridesOf(grid)
	for _, coords := range mortonOrder(grid) {
		var i uint64
		for d, c := range coords {
			i += c * strides[d]
		}
		if !present[i] || len(chunks[i]) == 0 {
			binary.LittleEndian.PutUint64(index[16*i:], math.MaxUint64)
			binary.LittleEndian.PutUint64(index[16*i+8:], math.MaxUint64)
			continue
		}
		binary.LittleEndian.PutUint64(index[16*i:], uint64(len(shard)))
		binary.LittleEndian.PutUint64(index[16*i+8:], uint64(len(chunks[i])))
		shard = append(shard, chunks[i]...)
	}
	encIndex, err := s.encodeIndex(ctx, grid, index)
	if err != nil {
		return nil, err
	}
	if s.indexAtStart {
		copy(shard, encIndex)
		return shard, nil
	}
	return append(shard, encIndex...), nil
}

// emptyShard returns a shard without inner chunks: an index that marks each
// one missing.
func (s *shardingCodec) emptyShard(ctx context.Context, shape []uint64) ([]byte, error) {
	grid, err := s.gridShape(shape)
	if err != nil {
		return nil, err
	}
	return s.encodeIndex(ctx, grid, bytes.Repeat([]byte{0xff}, 16*int(numElements(grid))))
}

// encodeIndex encodes the (offset, nbytes) pairs of a shard index.
func (s *shardingCodec) encodeIndex(ctx context.Context, grid []uint64, index []byte) ([]byte, error) {
	spec := s.indexSpec(grid)
	enc, err := s.indexPipe.encode(ctx, &NDArray{Shape: spec.Shape, DataType: indexType, Data: index}, spec)
	if err != nil {
		return nil, err
	}
	if size := s.indexSize(grid); int64(len(enc)) != size {
		return nil, fmt.Errorf("zarr: shard index encoded to %d bytes, expected %d", len(enc), size)
	}
	return enc, nil
}

// mortonOrder lists the coordinates of grid in zarr-python's "compressed"
// Morton order: bits interleaved with dimension 0 least significant, and
// dimensions dropping out once their coordinates have no more bits.
func mortonOrder(grid []uint64) [][]uint64 {
	nd := len(grid)
	nbits := make([]int, nd)
	maxBits, total := 0, 0
	for d, n := range grid {
		if n > 1 {
			nbits[d] = bits.Len64(n - 1)
		}
		maxBits = max(maxBits, nbits[d])
		total += nbits[d]
	}
	count := numElements(grid)
	out := make([][]uint64, 0, count)
	decode := func(z uint64) []uint64 {
		c := make([]uint64, nd)
		in := 0
		for b := 0; b < maxBits; b++ {
			for d := 0; d < nd; d++ {
				if b < nbits[d] {
					c[d] |= (z >> in & 1) << b
					in++
				}
			}
		}
		return c
	}
	if total < 63 && uint64(1)<<total <= 4*count {
		for z := uint64(0); z < 1<<total; z++ {
			c := decode(z)
			ok := true
			for d := range c {
				if c[d] >= grid[d] {
					ok = false
					break
				}
			}
			if ok {
				out = append(out, c)
			}
		}
		return out
	}
	// Sparse case: sort all coordinates by their Morton code.
	type item struct {
		code []uint64 // little-endian multiword code
		c    []uint64
	}
	items := make([]item, 0, count)
	words := (total + 63) / 64
	forEachIndex(grid, func(_ uint64, coords []uint64) bool {
		code := make([]uint64, max(words, 1))
		in := 0
		for b := 0; b < maxBits; b++ {
			for d := 0; d < nd; d++ {
				if b < nbits[d] {
					code[in/64] |= (coords[d] >> b & 1) << (in % 64)
					in++
				}
			}
		}
		items = append(items, item{code, slices.Clone(coords)})
		return true
	})
	sort.SliceStable(items, func(a, b int) bool {
		x, y := items[a].code, items[b].code
		for w := len(x) - 1; w >= 0; w-- {
			if x[w] != y[w] {
				return x[w] < y[w]
			}
		}
		return false
	})
	for _, it := range items {
		out = append(out, it.c)
	}
	return out
}

// ---------------------------------------------------------------------------
// Partial reads

// byteSource reads a range of a stored object; ok is false if it is absent.
type byteSource func(ctx context.Context, r ByteRange) (data []byte, ok bool, err error)

func bytesSource(b []byte) byteSource {
	return func(_ context.Context, r ByteRange) ([]byte, bool, error) {
		off, end, err := r.resolve(int64(len(b)))
		if err != nil {
			return nil, false, err
		}
		return b[off:end], true, nil
	}
}

// subSource is the byte range [off, off+n) of src.
func subSource(src byteSource, off, n int64) byteSource {
	return func(ctx context.Context, r ByteRange) ([]byte, bool, error) {
		o, e, err := r.resolve(n)
		if err != nil {
			return nil, false, err
		}
		return src(ctx, ByteRange{Offset: off + o, Length: e - o})
	}
}

// errChanged means that a stored value is not the one it was.
var errChanged = errors.New("zarr: the value was changed")

// ofVersion returns src for reads of a value in the given version. They fail
// with errChanged if it is of another one now, or gone.
func (src byteSource) ofVersion(version string) byteSource {
	return func(ctx context.Context, r ByteRange) ([]byte, bool, error) {
		ctx, info := expectReport(ctx)
		data, ok, err := src(ctx, r)
		if err == nil && (!ok || info().Version != version) {
			err = errChanged
		}
		return data, ok, err
	}
}

// innerTask is the part of a projection that falls in one inner chunk.
type innerTask struct {
	linear uint64 // the inner chunk's position in the shard's grid
	proj   projection
}

// innerTasks splits a projection onto a shard by inner chunk.
func (s *shardingCodec) innerTasks(grid []uint64, proj projection) []innerTask {
	var tasks []innerTask
	strides := stridesOf(grid)
	proj.split(s.inner, func(coords []uint64, p projection) bool {
		var i uint64
		for d, c := range coords {
			i += c * strides[d]
		}
		tasks = append(tasks, innerTask{i, p})
		return true
	})
	return tasks
}

// readPartial copies the projected part of a shard into out, reading only
// the index and the inner chunks the projection touches. Where the shard or an
// inner chunk is missing it stores fill, or nothing if that is nil because out
// holds the fill value already. It makes up to concurrency requests at once
// and decodes as many inner chunks at once as coding allows. kept is where the
// shard's index may be from an earlier read, and where it is put.
func (s *shardingCodec) readPartial(ctx context.Context, src byteSource, spec ChunkSpec, proj projection, out *NDArray, outStrides []uint64, concurrency int, coding limiter, kept *indexSlot, fill *fillValue) error {
	grid, err := s.gridShape(spec.Shape)
	if err != nil {
		return err
	}
	tasks := s.innerTasks(grid, proj)
	if len(tasks) == 0 {
		return nil
	}
	if uint64(len(tasks)) == numElements(grid) {
		// Every inner chunk is needed: fetch the shard at once.
		data, ok, err := src(ctx, ByteRange{})
		if err != nil {
			return err
		}
		if !ok {
			fillProjected(out, outStrides, spec.Shape, proj, fill)
			return nil
		}
		src, kept = bytesSource(data), nil
	}
	ix, version := kept.get()
	// Only a request shows whether the kept index still is the shard's.
	if needs, missing, err := ix.locate(tasks); err == nil && len(needs) > 0 {
		err := s.readInner(ctx, src.ofVersion(version), needs, spec, out, outStrides, concurrency, coding, fill)
		if err == nil {
			s.fillInner(out, outStrides, missing, fill)
			return nil
		}
		kept.put(nil, "")
		if !errors.Is(err, errChanged) && !errors.Is(err, ErrOutOfRange) {
			return err // not because the index is an old one
		}
		// Parts of the old shard may be in out already.
		if fill == nil {
			again := spec.fill()
			fill = &again
		}
	}
	reportCtx, info := expectReport(ctx)
	raw, ok, err := src(reportCtx, s.indexRange(grid))
	if err != nil {
		return err
	}
	if !ok {
		fillProjected(out, outStrides, spec.Shape, proj, fill)
		return nil
	}
	if ix, err = s.decodeIndex(ctx, raw, grid); err != nil {
		return err
	}
	kept.put(ix, info().Version)
	needs, missing, err := ix.locate(tasks)
	if err != nil {
		return err
	}
	s.fillInner(out, outStrides, missing, fill)
	return s.readInner(ctx, src, needs, spec, out, outStrides, concurrency, coding, fill)
}

// fillInner stores fill, unless it is nil, for the parts of inner chunks that
// are missing.
func (s *shardingCodec) fillInner(out *NDArray, outStrides []uint64, missing []projection, fill *fillValue) {
	for _, proj := range missing {
		fillProjected(out, outStrides, s.inner, proj, fill)
	}
}

// readInner copies the needed parts of a shard's inner chunks into out. fill is
// for what is missing inside those that are shards themselves.
func (s *shardingCodec) readInner(ctx context.Context, src byteSource, needs []innerNeed, spec ChunkSpec, out *NDArray, outStrides []uint64, concurrency int, coding limiter, fill *fillValue) error {
	innerSpec := spec.withShape(s.inner)
	nested := s.innerPipe.sharding()
	p := newPool(ctx, concurrency)
	decode := func(ctx context.Context, data []byte, proj projection) error {
		c, err := s.innerPipe.view(ctx, data, innerSpec)
		if err != nil {
			return fmt.Errorf("zarr: decoding inner chunk: %w", err)
		}
		gather(out, outStrides, c, proj)
		return nil
	}
	if nested != nil {
		for _, nd := range needs {
			if !p.do(func() error {
				return nested.readPartial(p.ctx, subSource(src, int64(nd.off), int64(nd.n)), innerSpec, nd.proj, out, outStrides, 1, coding, nil, fill)
			}) {
				break
			}
		}
		return p.wait()
	}
	// Coalesce nearby inner chunks into one request, as zarr-python does
	// (gaps up to 1 MiB, requests up to 16 MiB).
	const maxGap, maxSpan = 1 << 20, 16 << 20
	sort.Slice(needs, func(i, j int) bool { return needs[i].off < needs[j].off })
	for i := 0; i < len(needs); {
		j, end := i+1, needs[i].off+needs[i].n
		for j < len(needs) && needs[j].off <= end+maxGap && needs[j].off+needs[j].n-needs[i].off <= maxSpan {
			end = max(end, needs[j].off+needs[j].n)
			j++
		}
		group, start := needs[i:j], needs[i].off
		if !p.do(func() error {
			data, ok, err := src(p.ctx, ByteRange{Offset: int64(start), Length: int64(end - start)})
			if err != nil {
				return err
			}
			if !ok {
				// The shard was deleted after its index was read.
				for _, nd := range group {
					fillProjected(out, outStrides, s.inner, nd.proj, fill)
				}
				return nil
			}
			if uint64(len(data)) != end-start {
				return fmt.Errorf("zarr: inner chunk range [%d, %d) outside the shard", start, end)
			}
			return coding.each(p.ctx, len(group), func(k int) error {
				nd := group[k]
				return decode(p.ctx, data[nd.off-start:nd.off-start+nd.n], nd.proj)
			})
		}) {
			break
		}
		i = j
	}
	return p.wait()
}

// indexCache keeps the indexes of the shards read last, each with the version
// of the shard it is from.
type indexCache struct {
	limit int // bytes

	mu    sync.Mutex
	size  int
	items map[string]*list.Element // by the shard's coordinates
	order list.List                // of *indexItem, the one used last first
}

type indexItem struct {
	shard, version string
	index          shardIndex
}

// size is about how much memory the item takes.
func (x *indexItem) size() int { return 8*len(x.index) + len(x.shard) + len(x.version) + 200 }

// indexSlot is the place of one shard's index in a cache. A nil slot is
// always empty.
type indexSlot struct {
	cache *indexCache
	shard string
}

func (c *indexCache) of(coords []uint64) *indexSlot {
	if c == nil {
		return nil
	}
	return &indexSlot{c, fmt.Sprint(coords)}
}

func (s *indexSlot) get() (ix shardIndex, version string) {
	if s == nil {
		return nil, ""
	}
	c := s.cache
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.items[s.shard]
	if !ok {
		return nil, ""
	}
	c.order.MoveToFront(e)
	x := e.Value.(*indexItem)
	return x.index, x.version
}

// put keeps ix in place of the shard's index so far, or none if its version is
// not known. It makes room by dropping the indexes not used for longest.
func (s *indexSlot) put(ix shardIndex, version string) {
	if s == nil {
		return
	}
	c := s.cache
	c.mu.Lock()
	defer c.mu.Unlock()
	drop := func(e *list.Element) {
		x := c.order.Remove(e).(*indexItem)
		delete(c.items, x.shard)
		c.size -= x.size()
	}
	if e, ok := c.items[s.shard]; ok {
		drop(e)
	}
	x := &indexItem{shard: s.shard, version: version, index: ix}
	if version == "" || x.size() > c.limit {
		return
	}
	for c.size+x.size() > c.limit {
		drop(c.order.Back())
	}
	if c.items == nil {
		c.items = map[string]*list.Element{}
	}
	c.items[s.shard] = c.order.PushFront(x)
	c.size += x.size()
}

// ---------------------------------------------------------------------------
// Partial writes

// writePartial applies a write to a shard: inner chunks the projection
// touches are merged (decoding existing data only when partly covered) and
// re-encoded, as many at once as coding allows; all others keep their encoded
// bytes. existing is the current shard (nil if absent). It returns the new
// shard, or nil if it holds no inner chunks.
func (s *shardingCodec) writePartial(ctx context.Context, existing []byte, spec ChunkSpec, proj projection, data *NDArray, dataStrides []uint64, coding limiter) ([]byte, error) {
	grid, err := s.gridShape(spec.Shape)
	if err != nil {
		return nil, err
	}
	n := numElements(grid)
	chunks := make([][]byte, n)
	present := make([]bool, n)
	if existing != nil {
		r, err := s.indexRange(grid).bounds(int64(len(existing)))
		if err != nil {
			return nil, err
		}
		ix, err := s.decodeIndex(ctx, existing[r[0]:r[1]], grid)
		if err != nil {
			return nil, err
		}
		for i := uint64(0); i < n; i++ {
			off, l, ok := ix.entry(i)
			if !ok {
				continue
			}
			if off > uint64(len(existing)) || l > uint64(len(existing))-off {
				return nil, fmt.Errorf("zarr: shard index entry out of range")
			}
			chunks[i], present[i] = existing[off:off+l], true
		}
	}
	innerSpec := spec.withShape(s.inner)
	fill := spec.fill()
	tasks := s.innerTasks(grid, proj)
	err = coding.each(ctx, len(tasks), func(k int) error {
		i, p := tasks[k].linear, tasks[k].proj
		var c *NDArray
		var err error
		if p.covers(s.inner) || !present[i] {
			c = newFilled(s.inner, spec.DataType, fill)
		} else if c, err = s.innerPipe.decode(ctx, chunks[i], innerSpec); err != nil {
			return fmt.Errorf("zarr: decoding inner chunk: %w", err)
		}
		scatter(c, data, dataStrides, p)
		if !s.writeEmpty && innerSpec.isFill(c) {
			chunks[i], present[i] = nil, false
			return nil
		}
		chunks[i], err = s.innerPipe.encode(ctx, c, innerSpec)
		present[i] = true
		return err
	})
	if err != nil {
		return nil, err
	}
	return s.assemble(ctx, grid, chunks, present)
}

// fullProjection selects every element of a chunk, in order.
func fullProjection(shape []uint64) projection {
	p := make(orthoProj, len(shape))
	for d, n := range shape {
		p[d] = dimProj{start: 0, step: 1, n: n, out: 0}
	}
	return p
}

// copyBox copies the box of the given shape at srcOff in src to dstOff in dst.
func copyBox(dst *NDArray, dstOff []uint64, src *NDArray, srcOff []uint64, box []uint64) {
	nd := len(box)
	p := make(orthoProj, nd)
	clipped := make([]uint64, nd)
	for d := range box {
		// Clip to both arrays.
		b := box[d]
		if srcOff[d] >= src.Shape[d] || dstOff[d] >= dst.Shape[d] {
			return
		}
		b = min(b, src.Shape[d]-srcOff[d], dst.Shape[d]-dstOff[d])
		clipped[d] = b
		p[d] = dimProj{start: srcOff[d], step: 1, n: b, out: dstOff[d]}
	}
	gather(dst, stridesOf(dst.Shape), src, p)
}

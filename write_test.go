package zarr

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// counter is a bytes codec that counts encodes and decodes, to check how
// much work partial writes and reads do.
type counter struct{ enc, dec *atomic.Int64 }

func (c counter) Encode(in []byte) ([]byte, error) { c.enc.Add(1); return in, nil }
func (c counter) Decode(in []byte) ([]byte, error) { c.dec.Add(1); return in, nil }

var encodes, decodes atomic.Int64

func init() {
	RegisterCodec("test.counter", func(json.RawMessage, ChunkSpec) (any, error) {
		return counter{&encodes, &decodes}, nil
	})
}

// recordingStore counts reads and the bytes they return.
type recordingStore struct {
	*MemoryStore
	mu     sync.Mutex
	gets   int
	ranged int
	bytes  int
}

func (s *recordingStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	b, ok, err := s.MemoryStore.Get(ctx, key, r)
	s.mu.Lock()
	s.gets++
	if !r.IsFull() {
		s.ranged++
	}
	s.bytes += len(b)
	s.mu.Unlock()
	return b, ok, err
}

func (s *recordingStore) reset() { s.mu.Lock(); s.gets, s.ranged, s.bytes = 0, 0, 0; s.mu.Unlock() }

// A small write to a sharded array decodes and re-encodes only the inner
// chunks it touches; reads fetch only the inner chunks they need.
func TestPartialShardIO(t *testing.T) {
	ctx := context.Background()
	st := &recordingStore{MemoryStore: NewMemoryStore()}
	a, err := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{64, 64}, ChunkShape: []uint64{8, 8}, ShardShape: []uint64{64, 64},
		DataType: "float32", Compressors: []CodecSpec{CodecJSON("test.counter", "")}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	encodes.Store(0) // creating the array checks the codec with an empty encode
	decodes.Store(0)
	vals := make([]float32, 64*64)
	for i := range vals {
		vals[i] = float32(i)
	}
	data, _ := FromSlice([]uint64{64, 64}, vals)
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	if e, d := encodes.Swap(0), decodes.Swap(0); e != 64 || d != 0 {
		t.Fatalf("full write: %d encodes, %d decodes; want 64, 0", e, d)
	}
	before, _, _ := st.MemoryStore.Get(ctx, "a/c/0/0", ByteRange{})

	one, _ := FromSlice([]uint64{}, []float32{-1})
	if err := a.Set(ctx, one, Index(10), Index(20)); err != nil {
		t.Fatal(err)
	}
	if e, d := encodes.Swap(0), decodes.Swap(0); e != 1 || d != 1 {
		t.Fatalf("one-element write: %d encodes, %d decodes; want 1, 1", e, d)
	}
	// Untouched inner chunks keep their bytes (in Morton order, moved).
	after, _, _ := st.MemoryStore.Get(ctx, "a/c/0/0", ByteRange{})
	if len(after) != len(before) || bytes.Equal(after, before) {
		t.Fatalf("shard sizes %d -> %d", len(before), len(after))
	}

	st.reset()
	got, err := a.Get(ctx, Slice(7, 9), Slice(15, 17))
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := got.Values(); !slices.Equal(v.([]float32), []float32{463, 464, 527, 528}) {
		t.Fatalf("read back %v", v)
	}
	// The index, then the 4 inner chunks the region overlaps in one
	// coalesced request.
	if st.ranged != 2 || decodes.Swap(0) != 4 {
		t.Errorf("partial read: %d ranged reads of %d", st.ranged, st.gets)
	}
	// A whole-shard write with all fill deletes the shard.
	zeros, _ := FromSlice([]uint64{64, 64}, make([]float32, 64*64))
	if err := a.Set(ctx, zeros); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := st.MemoryStore.Get(ctx, "a/c/0/0", ByteRange{}); ok {
		t.Error("all-fill shard was not deleted")
	}
}

func TestWriteDeletesFillChunks(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	arr, err := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "float64", FillValue: math.NaN()}, nil)
	if err != nil {
		t.Fatal(err)
	}
	nan, _ := FromSlice([]uint64{2}, []float64{math.NaN(), math.NaN()})
	vals, _ := FromSlice([]uint64{4}, []float64{1, 2, 3, 4})
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	chunks := func() []string { k, _ := st.List(ctx, "a/c/"); return k }
	must(arr.Write(ctx, []uint64{0}, nan))
	if len(chunks()) != 0 {
		t.Fatalf("chunks %v", chunks())
	}
	must(arr.Write(ctx, []uint64{0}, vals))
	if len(chunks()) != 2 {
		t.Fatalf("chunks %v", chunks())
	}
	must(arr.Write(ctx, []uint64{2}, nan))
	if !slices.Equal(chunks(), []string{"a/c/0"}) {
		t.Errorf("all-fill chunk was not deleted: %v", chunks())
	}
	// With WriteEmptyChunks, fill chunks are stored.
	arr2, _ := OpenArray(ctx, st, "a", &Options{WriteEmptyChunks: true})
	must(arr2.Write(ctx, []uint64{2}, nan))
	if len(chunks()) != 2 {
		t.Errorf("WriteEmptyChunks: chunks %v", chunks())
	}
}

// Every selection kind reads what a reference implementation computes
// element by element, and writes go where reads find them.
func TestSelectionsAgainstReference(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(9))
	for _, spec := range []ArraySpec{
		{Shape: []uint64{9, 7}, ChunkShape: []uint64{4, 3}, DataType: "int32"},
		{Shape: []uint64{9, 7}, ChunkShape: []uint64{2, 3}, ShardShape: []uint64{4, 6}, DataType: "int32", Compressors: []CodecSpec{}},
		{Shape: []uint64{9, 7}, ChunkShape: []uint64{4, 3}, ChunkEdges: [][]uint64{{1, 3, 5}, nil}, DataType: "int32"},
		{ZarrFormat: 2, Shape: []uint64{9, 7}, ChunkShape: []uint64{4, 3}, DataType: "<i4", Order: "F"},
	} {
		a, err := CreateArray(ctx, NewMemoryStore(), "a", spec, nil)
		if err != nil {
			t.Fatal(err)
		}
		ref := make([]int32, 63)
		for i := range ref {
			ref[i] = int32(i)
		}
		d, _ := FromSlice([]uint64{9, 7}, ref)
		if err := a.Set(ctx, d); err != nil {
			t.Fatal(err)
		}
		at := func(i, j int64) int32 { return ref[i*7+j] }
		for range 200 {
			r0, r1 := randDim(rng, 9), randDim(rng, 7)
			got, err := a.Get(ctx, r0.sel, r1.sel)
			if err != nil {
				t.Fatalf("%v %v: %v", r0.sel, r1.sel, err)
			}
			var want []int32
			for _, i := range r0.idx {
				for _, j := range r1.idx {
					want = append(want, at(i, j))
				}
			}
			v, _ := got.Values()
			if !slices.Equal(v.([]int32), want) {
				t.Fatalf("Get(%v, %v) = %v, want %v", r0.sel, r1.sel, v, want)
			}
		}
		pts, _ := a.GetCoordinates(ctx, []int64{8, 0, -1, 3}, []int64{6, 0, 0, -2})
		if v, _ := pts.Values(); !slices.Equal(v.([]int32), []int32{62, 0, 56, 26}) {
			t.Errorf("points = %v", v)
		}
		// Write through a mask and read it back with the same mask.
		mask := make([]bool, 63)
		for i := range mask {
			mask[i] = i%5 == 0
		}
		m, _ := FromSlice([]uint64{9, 7}, mask)
		neg := make([]int32, 13)
		for i := range neg {
			neg[i] = -int32(i)
		}
		nd, _ := FromSlice([]uint64{13}, neg)
		if err := a.SetMask(ctx, nd, m); err != nil {
			t.Fatal(err)
		}
		back, _ := a.GetMask(ctx, m)
		if v, _ := back.Values(); !slices.Equal(v.([]int32), neg) {
			t.Errorf("mask round trip = %v", v)
		}
	}
}

type dimRef struct {
	sel DimSelector
	idx []int64
}

func randDim(rng *rand.Rand, n int64) dimRef {
	switch rng.Intn(4) {
	case 0:
		i := rng.Int63n(n)
		return dimRef{Index(i - n*int64(rng.Intn(2))), []int64{i}}
	case 1:
		start, stop, step := rng.Int63n(n+1), rng.Int63n(n+1), 1+rng.Int63n(3)
		var idx []int64
		for i := start; i < stop; i += step {
			idx = append(idx, i)
		}
		return dimRef{SliceStep(start, stop, step), idx}
	case 2:
		var idx []int64
		for range rng.Intn(int(n) + 2) {
			idx = append(idx, rng.Int63n(n))
		}
		return dimRef{IndicesSelector(idx), idx}
	}
	m := make([]bool, n)
	var idx []int64
	for i := range m {
		if m[i] = rng.Intn(2) == 0; m[i] {
			idx = append(idx, int64(i))
		}
	}
	return dimRef{MaskSelector(m), idx}
}

func TestResizeAndAppend(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	a, _ := CreateArray(ctx, st, "a", ArraySpec{Shape: []uint64{4, 4}, ChunkShape: []uint64{2, 2}, DataType: "uint8"}, nil)
	d, _ := FromSlice([]uint64{4, 4}, slices.Repeat([]uint8{1}, 16))
	a.Set(ctx, d)
	if err := a.Resize(ctx, []uint64{3, 1}); err != nil {
		t.Fatal(err)
	}
	keys, _ := st.List(ctx, "a/c/")
	if !slices.Equal(keys, []string{"a/c/0/0", "a/c/1/0"}) {
		t.Errorf("after shrinking: %v", keys)
	}
	reopened, _ := OpenArray(ctx, st, "a", nil)
	if !slices.Equal(reopened.Shape(), []uint64{3, 1}) {
		t.Errorf("shape %v", reopened.Shape())
	}
	row, _ := FromSlice([]uint64{2, 1}, []uint8{7, 8})
	if err := a.Append(ctx, row, 0); err != nil {
		t.Fatal(err)
	}
	all, _ := a.ReadAll(ctx)
	if !slices.Equal(all.Data, []uint8{1, 1, 1, 7, 8}) || !slices.Equal(all.Shape, []uint64{5, 1}) {
		t.Errorf("after append: %v %v", all.Shape, all.Data)
	}
}

// deleteCounter counts deletions and fails those past the 100th, so that
// a resize visiting a huge grid position by position fails fast.
type deleteCounter struct {
	*MemoryStore
	deletes atomic.Int64
}

func (s *deleteCounter) Delete(ctx context.Context, key string) error {
	if s.deletes.Add(1) > 100 {
		return fmt.Errorf("deleted more than 100 keys")
	}
	return s.MemoryStore.Delete(ctx, key)
}

// Shrinking a sparse array over a huge grid deletes the stored chunks
// outside the new shape, found by listing, without visiting every chunk
// position: 2^64 - 3·2^32 of them for 3 rows, a count that overflows
// uint64 (to 0) for none. Growing it again shows the fill value.
func TestResizeHugeSparse(t *testing.T) {
	ctx := context.Background()
	const n = 1 << 32
	shape := []uint64{n, n}
	for name, spec := range map[string]ArraySpec{
		"v3":       {Shape: shape, ChunkShape: []uint64{1, 1}, DataType: "uint8"},
		"v2":       {ZarrFormat: 2, Shape: shape, ChunkShape: []uint64{1, 1}, DataType: "|u1"},
		"template": {Shape: shape, ChunkShape: []uint64{1, 1}, DataType: "uint8", ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "{0}_{1}"}},
		"sharded":  {Shape: shape, ChunkShape: []uint64{1, 1}, ShardShape: []uint64{2, 2}, DataType: "uint8"},
	} {
		t.Run(name, func(t *testing.T) {
			s := &deleteCounter{MemoryStore: NewMemoryStore()}
			a, err := CreateArray(ctx, s, "a", spec, nil)
			if err != nil {
				t.Fatal(err)
			}
			meta := storeKeys(t, s.MemoryStore)
			at := func(i, j uint64) uint8 {
				t.Helper()
				v, err := a.Get(ctx, Index(int64(i)), Index(int64(j)))
				if err != nil {
					t.Fatal(err)
				}
				return v.Data[0]
			}
			for _, x := range []struct {
				i, j uint64
				v    uint8
			}{{0, 0, 42}, {5, 7, 43}} {
				v, _ := FromSlice([]uint64{}, []uint8{x.v})
				if err := a.Set(ctx, v, Index(int64(x.i)), Index(int64(x.j))); err != nil {
					t.Fatal(err)
				}
			}
			if err := a.Resize(ctx, []uint64{3, n}); err != nil {
				t.Fatal(err)
			}
			if got := at(0, 0); got != 42 {
				t.Errorf("(0, 0) reads %d after shrinking to 3 rows", got)
			}
			for _, rows := range []uint64{0, n} {
				if err := a.Resize(ctx, []uint64{rows, n}); err != nil {
					t.Fatal(err)
				}
			}
			if got, got2 := at(0, 0), at(5, 7); got != 0 || got2 != 0 {
				t.Errorf("after shrinking and growing: %d, %d", got, got2)
			}
			if keys := storeKeys(t, s.MemoryStore); !slices.Equal(keys, meta) {
				t.Errorf("store holds %v", keys)
			}
			if d := s.deletes.Load(); d > 10 {
				t.Errorf("%d deletions", d)
			}
		})
	}
}

func TestCountOutside(t *testing.T) {
	for _, c := range []struct {
		old, new []uint64
		n        uint64
		ok       bool
	}{
		{[]uint64{2, 2}, []uint64{2, 1}, 2, true},
		{[]uint64{4, 4}, []uint64{3, 1}, 13, true},
		{[]uint64{4, 4}, []uint64{5, 9}, 0, true},
		{[]uint64{}, []uint64{}, 0, true},
		{[]uint64{1 << 32, 1 << 32}, []uint64{1<<32 - 1, 1 << 32}, 1 << 32, true},
		{[]uint64{1 << 32, 1 << 32}, []uint64{0, 1 << 32}, 0, false},
		{[]uint64{1 << 32, 1 << 32, 0}, []uint64{0, 0, 0}, 0, true},
		// Each axis's count fits, their sum does not.
		{[]uint64{1 << 63, 2}, []uint64{1, 0}, 0, false},
	} {
		if n, ok := countOutside(c.old, c.new); n != c.n || ok != c.ok {
			t.Errorf("countOutside(%v, %v) = %d, %v; want %d, %v", c.old, c.new, n, ok, c.n, c.ok)
		}
	}
}

// Growing a rectilinear grid adds a chunk edge, which may be one more
// than parsing accepts; the array would then not open.
func TestResizeRectilinearEdges(t *testing.T) {
	ctx := context.Background()
	s := NewMemoryStore()
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{maxRectilinearEdges},
		ChunkEdges: [][]uint64{slices.Repeat([]uint64{1}, maxRectilinearEdges)}, DataType: "uint8"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	before := (&faultStore{MemoryStore: s}).snapshot()
	if err := a.Resize(ctx, []uint64{maxRectilinearEdges + 1}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("grew to %d edges: %v", maxRectilinearEdges+1, err)
	}
	if got := (&faultStore{MemoryStore: s}).snapshot(); !maps.Equal(got, before) {
		t.Errorf("store changed: %v", diffKeys(got, before))
	}
	if b, err := OpenArray(ctx, s, "a", nil); err != nil || b.Shape()[0] != maxRectilinearEdges {
		t.Errorf("reopened: %v", err)
	}
}

// Resize stores a scalar's shape as [], not null, which zarr-python
// refuses.
func TestResizeScalar(t *testing.T) {
	ctx := context.Background()
	for _, f := range []int{3, 2} {
		s := NewMemoryStore()
		a, err := CreateArray(ctx, s, "a", ArraySpec{ZarrFormat: f, DataType: "int8"}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := a.Resize(ctx, nil); err != nil {
			t.Fatal(err)
		}
		key := map[int]string{3: "a/zarr.json", 2: "a/.zarray"}[f]
		doc, _, _ := s.Get(ctx, key, ByteRange{})
		var probe struct{ Shape json.RawMessage }
		if err := json.Unmarshal(doc, &probe); err != nil || string(probe.Shape) != "[]" {
			t.Errorf("v%d: shape %s, %v", f, probe.Shape, err)
		}
	}
}

func TestGroupsAndConsolidation(t *testing.T) {
	ctx := context.Background()
	for _, format := range []int{2, 3} {
		st := NewMemoryStore()
		root, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"title": "t"}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := root.CreateArray(ctx, "x/y", ArraySpec{Shape: []uint64{3}, DataType: "int8"}, nil); err != nil {
			t.Fatal(err)
		}
		if _, err := root.CreateArray(ctx, "x/y", ArraySpec{Shape: []uint64{3}, DataType: "int8"}, nil); err == nil {
			t.Error("created over an existing array")
		}
		var walked []string
		root.Walk(ctx, func(rel string, n Node) error { walked = append(walked, fmt.Sprintf("%s:%T", rel, n)); return nil })
		if !slices.Equal(walked, []string{"x:*zarr.Group", "x/y:*zarr.Array"}) {
			t.Errorf("v%d walk = %v", format, walked)
		}
		if _, err := ConsolidateMetadata(ctx, st, ""); err != nil {
			t.Fatal(err)
		}
		g, _ := OpenGroup(ctx, st, "", nil)
		if !g.Consolidated() {
			t.Fatalf("v%d: not consolidated", format)
		}
		arr, err := g.OpenArray(ctx, "x/y")
		if err != nil || arr.ZarrFormat() != format {
			t.Errorf("v%d: consolidated lookup: %v", format, err)
		}
		if err := g.SetAttributes(ctx, map[string]any{"title": "new"}); err != nil {
			t.Fatal(err)
		}
		g2, _ := OpenGroup(ctx, st, "", nil)
		if g2.Attributes()["title"] != "new" {
			t.Errorf("v%d: attributes %v", format, g2.Attributes())
		}
	}
}

// Consolidating a group reads its descendants from the store, not from
// consolidated metadata stored below it, which may be older; groups
// opened on their own keep their snapshots. A snapshot that lists no
// members is a snapshot too. zarr-python 3.4.2 does the same.
func TestReconsolidate(t *testing.T) {
	ctx := context.Background()
	walk := func(g *Group) []string {
		t.Helper()
		var rels []string
		if err := g.Walk(ctx, func(rel string, _ Node) error { rels = append(rels, rel); return nil }); err != nil {
			t.Fatal(err)
		}
		return rels
	}
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			st := NewMemoryStore()
			spec := GroupSpec{ZarrFormat: format}
			must := func(_ any, err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			must(CreateGroup(ctx, st, "sub/first", spec, nil))
			must(ConsolidateMetadata(ctx, st, "sub"))
			must(CreateGroup(ctx, st, "sub/second", spec, nil))
			root, err := ConsolidateMetadata(ctx, st, "")
			if err != nil {
				t.Fatal(err)
			}
			want := []string{"sub", "sub/first", "sub/second"}
			reopened, err := OpenGroup(ctx, st, "", nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, g := range []*Group{root, reopened} {
				if got := walk(g); !slices.Equal(got, want) {
					t.Errorf("root lists %v, want %v", got, want)
				}
			}
			sub, err := OpenGroup(ctx, st, "sub", nil)
			if err != nil {
				t.Fatal(err)
			}
			if got := walk(sub); !slices.Equal(got, []string{"first"}) {
				t.Errorf("sub, opened with its own snapshot, lists %v", got)
			}

			st = NewMemoryStore()
			must(CreateGroup(ctx, st, "", spec, nil))
			empty, err := ConsolidateMetadata(ctx, st, "")
			if err != nil {
				t.Fatal(err)
			}
			must(CreateGroup(ctx, st, "late", spec, nil))
			if reopened, err = OpenGroup(ctx, st, "", nil); err != nil {
				t.Fatal(err)
			}
			for _, g := range []*Group{empty, reopened} {
				names, err := g.MemberNames(ctx)
				if !g.Consolidated() || err != nil || len(names) != 0 {
					t.Errorf("empty snapshot: consolidated %v, members %v, %v", g.Consolidated(), names, err)
				}
				if _, err := g.Member(ctx, "late"); !errors.Is(err, ErrNotFound) {
					t.Errorf("a member added later: %v", err)
				}
			}
		})
	}
}

// A group opened from its parent's consolidated metadata holds the part
// of the snapshot below it, and setting its attributes stores that part
// with them, as zarr-python 3.4.2 does: it then lists the same members
// when opened on its own. Setting a consolidated Zarr v2 group's
// attributes stores them in its .zmetadata too.
func TestConsolidatedGroupAttributes(t *testing.T) {
	ctx := context.Background()
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			st := NewMemoryStore()
			for _, p := range []string{"", "A", "A/sub"} {
				if _, err := CreateGroup(ctx, st, p, GroupSpec{ZarrFormat: format, Attributes: map[string]any{"p": p}}, nil); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := ConsolidateMetadata(ctx, st, ""); err != nil {
				t.Fatal(err)
			}
			root, err := OpenGroup(ctx, st, "", nil)
			if err != nil {
				t.Fatal(err)
			}
			members, err := root.Members(ctx)
			if err != nil || len(members) != 1 {
				t.Fatalf("root members: %v, %v", members, err)
			}
			a, ok := members[0].(*Group)
			if !ok {
				t.Fatalf("root member: got %T, want *Group", members[0])
			}
			if err := a.SetAttributes(ctx, map[string]any{"p": "A", "set": true}); err != nil {
				t.Fatal(err)
			}
			a, err = OpenGroup(ctx, st, "A", nil)
			if err != nil {
				t.Fatal(err)
			}
			if !a.Consolidated() {
				t.Fatal("A reopened without consolidated metadata")
			}
			if names, err := a.MemberNames(ctx); err != nil || !slices.Equal(names, []string{"sub"}) || a.Attributes()["set"] != true {
				t.Errorf("A reopened: members %v (%v), attributes %v", names, err, a.Attributes())
			}
			if err := root.SetAttributes(ctx, map[string]any{"p": "", "set": true}); err != nil {
				t.Fatal(err)
			}
			if format == 2 {
				zm, _, _ := st.Get(ctx, ".zmetadata", ByteRange{})
				if !strings.Contains(string(zm), `".zattrs": {"p": "", "set": true}`) {
					t.Errorf(".zmetadata keeps the old attributes: %s", zm)
				}
			}
		})
	}
}

// NewArray serves arrays from any ChunkSource, as Icechunk does. Arrays
// use their source from several goroutines at once.
type mapChunks struct {
	mu sync.Mutex
	m  map[string][]byte
}

func (s *mapChunks) GetChunk(_ context.Context, c []uint64, r ByteRange) ([]byte, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.m[fmt.Sprint(c)]
	if !ok {
		return nil, false, nil
	}
	b, err := r.Slice(v)
	return b, true, err
}
func (s *mapChunks) SetChunk(_ context.Context, c []uint64, d []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.m == nil {
		s.m = map[string][]byte{}
	}
	s.m[fmt.Sprint(c)] = d
	return nil
}
func (s *mapChunks) DeleteChunk(_ context.Context, c []uint64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.m, fmt.Sprint(c))
	return nil
}

func TestNewArrayWithChunkSource(t *testing.T) {
	ctx := context.Background()
	doc, err := ArraySpec{Shape: []uint64{6}, ChunkShape: []uint64{2}, ShardShape: []uint64{4}, DataType: "int16"}.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	src := &mapChunks{}
	a, err := NewArray(doc, src, nil)
	if err != nil {
		t.Fatal(err)
	}
	d, _ := FromSlice([]uint64{6}, []int16{1, 2, 3, 4, 5, 6})
	if err := a.Set(ctx, d); err != nil {
		t.Fatal(err)
	}
	if len(src.m) != 2 {
		t.Errorf("%d shards", len(src.m))
	}
	got, _ := a.Get(ctx, SliceStep(1, 6, 2))
	if v, _ := got.Values(); !slices.Equal(v.([]int16), []int16{2, 4, 6}) {
		t.Errorf("values %v", v)
	}
}

// frozenChunks returns the same buffer on every read and fails the test
// if anything modifies it (as a caching ChunkSource would see).
type frozenChunks struct {
	t    *testing.T
	data map[string][]byte
	orig map[string][]byte
	mu   sync.Mutex
}

func (f *frozenChunks) GetChunk(_ context.Context, c []uint64, r ByteRange) ([]byte, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	v, ok := f.data[fmt.Sprint(c)]
	if !ok {
		return nil, false, nil
	}
	b, err := r.Slice(v)
	return b, true, err
}

func (f *frozenChunks) SetChunk(_ context.Context, c []uint64, d []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.data[fmt.Sprint(c)], f.orig[fmt.Sprint(c)] = d, bytes.Clone(d)
	return nil
}

func (f *frozenChunks) DeleteChunk(_ context.Context, c []uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.data, fmt.Sprint(c))
	delete(f.orig, fmt.Sprint(c))
	return nil
}

func (f *frozenChunks) check() {
	f.mu.Lock()
	defer f.mu.Unlock()
	for k, v := range f.data {
		if !bytes.Equal(v, f.orig[k]) {
			f.t.Fatalf("chunk %s was modified in place", k)
		}
	}
}

// Arrays never modify the bytes a ChunkSource returns, even when chunks
// are uncompressed and writes are partial.
func TestSourceBytesAreNotModified(t *testing.T) {
	ctx := context.Background()
	for _, spec := range []ArraySpec{
		{Shape: []uint64{8}, ChunkShape: []uint64{4}, DataType: "int32", Compressors: []CodecSpec{}},
		{Shape: []uint64{8}, ChunkShape: []uint64{2}, ShardShape: []uint64{8}, DataType: "int32", Compressors: []CodecSpec{}},
		{Shape: []uint64{8}, ChunkShape: []uint64{4}, DataType: "int32", Compressors: []CodecSpec{Crc32c()}},
	} {
		doc, err := spec.Metadata()
		if err != nil {
			t.Fatal(err)
		}
		src := &frozenChunks{t: t, data: map[string][]byte{}, orig: map[string][]byte{}}
		a, err := NewArray(doc, src, nil)
		if err != nil {
			t.Fatal(err)
		}
		d, _ := FromSlice([]uint64{8}, []int32{1, 2, 3, 4, 5, 6, 7, 8})
		if err := a.Set(ctx, d); err != nil {
			t.Fatal(err)
		}
		one, _ := FromSlice([]uint64{}, []int32{-1})
		if err := a.Set(ctx, one, Index(1)); err != nil {
			t.Fatal(err)
		}
		c, _ := a.ReadChunk(ctx, []uint64{0})
		c.Data[0] = 99
		src.check()
		if shape, _ := a.SelectionShape(Index(1), Ellipsis); len(shape) != 0 {
			t.Errorf("SelectionShape = %v", shape)
		}
	}
}

// TestForEachOutside: resizing visits each chunk outside the new grid once
// and no other.
func TestForEachOutside(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for range 500 {
		nd := 1 + rng.Intn(4)
		oldGrid, newGrid := make([]uint64, nd), make([]uint64, nd)
		for d := range nd {
			oldGrid[d], newGrid[d] = uint64(rng.Intn(5)), uint64(rng.Intn(5))
		}
		seen := map[string]int{}
		forEachOutside(oldGrid, newGrid, func(c []uint64) bool {
			seen[fmt.Sprint(c)]++
			return true
		})
		want := 0
		forEachIndex(oldGrid, func(_ uint64, c []uint64) bool {
			outside := false
			for d := range c {
				outside = outside || c[d] >= newGrid[d]
			}
			if n := seen[fmt.Sprint(c)]; outside && n != 1 || !outside && n != 0 {
				t.Fatalf("%v -> %v: chunk %v visited %d times", oldGrid, newGrid, c, n)
			}
			if outside {
				want++
			}
			return true
		})
		if len(seen) != want {
			t.Fatalf("%v -> %v: visited %d chunks, %d are outside", oldGrid, newGrid, len(seen), want)
		}
	}
	n := 0
	forEachOutside([]uint64{4, 4}, []uint64{1, 1}, func([]uint64) bool { n++; return n < 3 })
	if n != 3 {
		t.Fatalf("did not stop: %d calls", n)
	}
}

// An array created with one name of a type takes data built with the
// other (#86): an array created as "bytes" is reopened as
// "variable_length_bytes", and "struct" and the legacy "structured" are
// the same type.
func TestDataTypeAliasWrite(t *testing.T) {
	ctx := context.Background()
	types := map[string]DataType{
		"bytes":                 MustDataType("bytes"),
		"variable_length_bytes": MustDataType("variable_length_bytes"),
	}
	for name, raw := range map[string]string{
		"struct":     `{"name": "struct", "configuration": {"fields": [{"name": "a", "data_type": "int16"}, {"name": "b", "data_type": "float64"}]}}`,
		"structured": `{"name": "structured", "configuration": {"fields": [["a", "int16"], ["b", "float64"]]}}`,
	} {
		d, err := ParseDataTypeJSON(json.RawMessage(raw))
		if err != nil {
			t.Fatal(err)
		}
		types[name] = d
	}
	structs := []map[string]any{{"a": 1, "b": 2.5}, {"a": -3, "b": -0.5}}
	values := map[string]any{
		"bytes":                 [][]byte{{1, 2}, {3}},
		"variable_length_bytes": [][]byte{{1, 2}, {3}},
		"struct":                structs,
		"structured":            structs,
	}
	for _, names := range [][2]string{{"bytes", "variable_length_bytes"}, {"struct", "structured"}} {
		if !types[names[0]].Equal(types[names[1]]) || !types[names[1]].Equal(types[names[0]]) {
			t.Errorf("%s and %s are unequal", names[0], names[1])
		}
		for _, created := range names {
			for _, given := range names {
				for _, format := range []int{3, 2} {
					spec := ArraySpec{ZarrFormat: format, Shape: []uint64{2}, Type: types[created]}
					if created == "bytes" {
						spec = ArraySpec{ZarrFormat: format, Shape: []uint64{2}, DataType: created}
					}
					a, err := CreateArray(ctx, NewMemoryStore(), "a", spec, nil)
					if err != nil {
						t.Fatalf("zarr_format %d, %s: %v", format, created, err)
					}
					d, err := FromValues([]uint64{2}, types[given], values[given])
					if err != nil {
						t.Fatal(err)
					}
					if err := a.Write(ctx, []uint64{0}, d); err != nil {
						t.Errorf("zarr_format %d: array created as %s (now %s), data of %s: %v", format, created, a.DataType().Name, given, err)
						continue
					}
					got, err := a.ReadAll(ctx)
					if err != nil || !bytes.Equal(got.Data, d.Data) || !slices.Equal(got.Strings, d.Strings) {
						t.Errorf("zarr_format %d, %s data in a %s array: read %v, %v", format, given, created, got, err)
					}
				}
			}
		}
	}
	// Other types stay apart.
	other, _ := ParseDataTypeJSON(json.RawMessage(`{"name": "structured", "configuration": {"fields": [["a", "int16"], ["c", "float64"]]}}`))
	for _, c := range [][2]DataType{
		{types["bytes"], MustDataType("string")},
		{types["struct"], other},
		{types["variable_length_bytes"], NullTerminatedBytes(2)},
	} {
		if c[0].Equal(c[1]) {
			t.Errorf("%s and %s are equal", c[0].Name, c[1].Name)
		}
	}
}

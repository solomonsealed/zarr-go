package zarr

import (
	"context"
	"errors"
	"maps"
	"math"
	"testing"
)

// Operations that fail, or that must fail, leave the store as it was:
// every check comes before the first key is written or deleted.

// rejectTree is faultTree plus a Zarr v2 array at m (holding 7, with "/"
// between chunk coordinates) under a Zarr v3 group document at the same
// path, which wins when m is opened, an empty array whose second axis is
// 2^62 long, at k the clashArray, whose chunks (1, 11) and (11, 1) share
// the key k/111 (holding 9), and at rect an int64 array of 20 elements
// in rectilinear chunks of 10.
func rejectTree(t *testing.T) map[string]string {
	t.Helper()
	ctx := context.Background()
	s := storeOf(faultTree(t))
	m, err := CreateArray(ctx, s, "m", ArraySpec{ZarrFormat: 2, DataType: "|u1", Shape: []uint64{1, 1}, ChunkShape: []uint64{1, 1},
		ChunkKeyEncoding: ChunkKeyEncoding{Separator: "/"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	seven, _ := FromSlice([]uint64{1, 1}, []uint8{7})
	if err := m.Set(ctx, seven); err != nil {
		t.Fatal(err)
	}
	if err := s.Set(ctx, "m/zarr.json", []byte(`{"zarr_format":3,"node_type":"group","attributes":{}}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := CreateArray(ctx, s, "long", ArraySpec{Shape: []uint64{0, 1 << 62}, ChunkShape: []uint64{1, 1 << 20}, DataType: "int8"}, nil); err != nil {
		t.Fatal(err)
	}
	s.data["k/zarr.json"], s.data["k/111"] = []byte(clashArray), []byte{9}
	if _, err := CreateArray(ctx, s, "rect", ArraySpec{Shape: []uint64{20}, ChunkEdges: [][]uint64{{10, 10}}, DataType: "int64"}, nil); err != nil {
		t.Fatal(err)
	}
	return (&faultStore{MemoryStore: s}).snapshot()
}

func storeOf(tree map[string]string) *MemoryStore {
	s := &MemoryStore{data: map[string][]byte{}}
	for k, v := range tree {
		s.data[k] = []byte(v)
	}
	return s
}

func TestRejectedOperations(t *testing.T) {
	tree := rejectTree(t)
	bg := context.Background()
	overwrite := &CreateOptions{Overwrite: true}
	arrayAt := func(s Store, p string) *Array {
		a, err := OpenArray(bg, s, p, nil)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	groupAt := func(s Store, p string) *Group {
		g, err := OpenGroup(bg, s, p, nil)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	lzma := func(cfg map[string]any) CodecSpec { return Codec("numcodecs.lzma", cfg) }
	int16s, _ := FromSlice([]uint64{2, 4}, make([]int16, 8))
	int32s := seqInt32(2, 4)
	seven, _ := FromSlice([]uint64{}, []uint8{7})
	row, _ := FromSlice([]uint64{1, 12}, make([]uint8, 12))
	clashing := ArraySpec{Shape: []uint64{12, 12}, ChunkShape: []uint64{1, 1}, DataType: "uint8",
		ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "{0}{1}"}}
	cases := []struct {
		name     string
		canceled bool // run with a context canceled beforehand (MemoryStore does not look)
		op       func(ctx context.Context, s *MemoryStore) error
	}{
		// A rejected append must not grow the array first.
		{name: "Append/data type", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Append(ctx, int16s, 0)
		}},
		{name: "Append/nil", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Append(ctx, nil, 0)
		}},
		{name: "Append/shape", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Append(ctx, seqInt32(2, 3), 0)
		}},
		{name: "Append/invalid data", op: func(ctx context.Context, s *MemoryStore) error {
			bad := &NDArray{Shape: []uint64{2, 4}, DataType: int32s.DataType, Data: int32s.Data[:5]}
			return arrayAt(s, "g/a").Append(ctx, bad, 0)
		}},
		{name: "Append/too long", op: func(ctx context.Context, s *MemoryStore) error {
			a := arrayAt(s, "long")
			return a.Append(ctx, &NDArray{Shape: []uint64{0, 1 << 62}, DataType: a.DataType(), Data: []byte{}}, 1)
		}},
		{name: "Append/overflow", op: func(ctx context.Context, s *MemoryStore) error {
			a := arrayAt(s, "long")
			return a.Append(ctx, &NDArray{Shape: []uint64{0, math.MaxUint64 - 1<<62 + 1}, DataType: a.DataType(), Data: []byte{}}, 1)
		}},
		{name: "Resize/too long", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Resize(ctx, []uint64{1 << 63, 4})
		}},
		// Growing a rectilinear grid adds a chunk reaching the new end,
		// here of 2^62 - 20 int64 elements, which could not be read.
		{name: "Resize/rectilinear chunk too large", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "rect").Resize(ctx, []uint64{1 << 62})
		}},
		// Without listing, the 2^64 chunk positions outside the new shape
		// would each have to be visited to find the one stored.
		{name: "Resize/huge grid unlistable", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(unlistableStore{s}, "huge").Resize(ctx, []uint64{0, 1 << 32})
		}},

		// Chunk keys must be distinct: new arrays need a template that
		// separates the numbers, and arrays stored without one are
		// read-only. Shrinking k would delete k/111 for chunk (11, 1),
		// which (1, 11) keeps.
		{name: "CreateArray/clashing keys", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/a", clashing, overwrite)
			return err
		}},
		{name: "Group.CreateArray/clashing keys", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateArray(ctx, "new", clashing, nil)
			return err
		}},
		{name: "Set/clashing keys", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "k").Set(ctx, seven, Index(1), Index(11))
		}},
		{name: "Resize/clashing keys", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "k").Resize(ctx, []uint64{2, 12})
		}},
		{name: "Append/clashing keys", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "k").Append(ctx, row, 0)
		}},

		// A store that cannot list cannot show the chunks Overwrite must
		// delete.
		{name: "CreateArray/overwrite unlistable", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, unlistableStore{s}, "g/a", ArraySpec{Shape: []uint64{6, 4}, ChunkShape: []uint64{2, 2}, DataType: "int32"}, overwrite)
			return err
		}},
		{name: "CreateGroup/overwrite unlistable", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, unlistableStore{s}, "g", GroupSpec{}, overwrite)
			return err
		}},

		// A Zarr v2 array under a Zarr v3 group document is still an array.
		{name: "CreateGroup/mixed parent", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, s, "m/0", GroupSpec{}, overwrite)
			return err
		}},
		{name: "CreateGroup/mixed parent/v2", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, s, "m/0", GroupSpec{ZarrFormat: 2}, overwrite)
			return err
		}},
		{name: "CreateArray/mixed parent", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "m/0", ArraySpec{Shape: []uint64{1}, DataType: "int8"}, overwrite)
			return err
		}},
		{name: "CreateArray/mixed grandparent", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "m/0/x", ArraySpec{Shape: []uint64{1}, DataType: "int8"}, nil)
			return err
		}},

		// Member names must name a member, not the group itself.
		{name: "Group.CreateGroup/empty name", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateGroup(ctx, "", GroupSpec{}, overwrite)
			return err
		}},
		{name: "Group.CreateGroup/slash", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateGroup(ctx, "/", GroupSpec{}, overwrite)
			return err
		}},
		{name: "Group.CreateGroup/empty part", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateGroup(ctx, "h//x", GroupSpec{}, overwrite)
			return err
		}},
		{name: "Group.CreateArray/slash", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "v2").CreateArray(ctx, "//", ArraySpec{Shape: []uint64{1}, DataType: "|i1"}, overwrite)
			return err
		}},

		// Group formats other than 2 and 3 are refused, as for arrays.
		{name: "CreateGroup/format 4", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, s, "g", GroupSpec{ZarrFormat: 4}, overwrite)
			return err
		}},
		{name: "CreateGroup/format 1", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, s, "v2", GroupSpec{ZarrFormat: 1}, overwrite)
			return err
		}},
		{name: "CreateArray/format 4", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/a", ArraySpec{ZarrFormat: 4, Shape: []uint64{1}, DataType: "int8"}, overwrite)
			return err
		}},
		{name: "Group.CreateGroup/format -1", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateGroup(ctx, "h", GroupSpec{ZarrFormat: -1}, overwrite)
			return err
		}},

		// Codec options checked only when encoding are checked on creation.
		{name: "CreateArray/lzma format", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/a", ArraySpec{Shape: []uint64{4}, DataType: "int8",
				Compressors: []CodecSpec{lzma(map[string]any{"format": 99})}}, overwrite)
			return err
		}},
		{name: "CreateArray/lzma check", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/a", ArraySpec{Shape: []uint64{4}, DataType: "int8",
				Compressors: []CodecSpec{lzma(map[string]any{"check": 99})}}, overwrite)
			return err
		}},
		{name: "CreateArray/lzma preset", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/a", ArraySpec{Shape: []uint64{4}, DataType: "int8",
				Compressors: []CodecSpec{lzma(map[string]any{"preset": 99})}}, overwrite)
			return err
		}},
		{name: "CreateArray/lzma in shards", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "g/s", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{4}, DataType: "int8",
				Codecs: []CodecSpec{Sharding([]uint64{2}, []CodecSpec{Bytes(""), lzma(map[string]any{"format": 99})}, nil, "end")}}, overwrite)
			return err
		}},
		{name: "CreateArray/lzma/v2", op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "v2/b", ArraySpec{ZarrFormat: 2, Shape: []uint64{4}, DataType: "|i1",
				Compressors: []CodecSpec{lzma(map[string]any{"format": 99})}}, overwrite)
			return err
		}},

		// A context canceled beforehand stops writes and deletions even
		// when the store does not look at it.
		{name: "CreateGroup/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateGroup(ctx, s, "g", GroupSpec{}, overwrite)
			return err
		}},
		{name: "CreateArray/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			_, err := CreateArray(ctx, s, "v2/b", ArraySpec{ZarrFormat: 2, Shape: []uint64{1}, DataType: "|i1"}, overwrite)
			return err
		}},
		{name: "Group.CreateArray/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			_, err := groupAt(s, "g").CreateArray(ctx, "new", ArraySpec{Shape: []uint64{1}, DataType: "int8"}, nil)
			return err
		}},
		{name: "Set/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Set(ctx, int32s, Slice(0, 2))
		}},
		{name: "Append/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Append(ctx, int32s, 0)
		}},
		{name: "Resize/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").Resize(ctx, []uint64{2, 2})
		}},
		{name: "Array.SetAttributes/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "v2/b").SetAttributes(ctx, map[string]any{"y": 2})
		}},
		{name: "Group.SetAttributes/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			return groupAt(s, "g").SetAttributes(ctx, map[string]any{"z": 3})
		}},
		{name: "Array.SetAttributes/not JSON", op: func(ctx context.Context, s *MemoryStore) error {
			return arrayAt(s, "g/a").SetAttributes(ctx, map[string]any{"c": make(chan int)})
		}},
		{name: "Group.SetAttributes/not JSON", op: func(ctx context.Context, s *MemoryStore) error {
			return groupAt(s, "v2/c").SetAttributes(ctx, map[string]any{"c": make(chan int)})
		}},
		{name: "ConsolidateMetadata/canceled", canceled: true, op: func(ctx context.Context, s *MemoryStore) error {
			_, err := ConsolidateMetadata(ctx, s, "g")
			return err
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := storeOf(tree)
			ctx, cancel := context.WithCancel(bg)
			defer cancel()
			if c.canceled {
				cancel()
			}
			err := c.op(ctx, s)
			switch {
			case err == nil:
				t.Error("succeeded")
			case c.canceled && !errors.Is(err, context.Canceled):
				t.Errorf("got %v, want context.Canceled", err)
			}
			if got := (&faultStore{MemoryStore: s}).snapshot(); !maps.Equal(got, tree) {
				t.Errorf("error %v, store changed: %v", err, diffKeys(got, tree))
			}
		})
	}
}

// Stored group documents must declare their own format, as array
// metadata must; zarr-python refuses the same documents.
func TestGroupDocumentFormat(t *testing.T) {
	ctx := context.Background()
	v3 := func(doc string) map[string]string { return map[string]string{"zarr.json": doc} }
	cases := []struct {
		name   string
		tree   map[string]string
		member string // opened from the root when set
	}{
		{name: "v3/format 4", tree: v3(`{"zarr_format":4,"node_type":"group","attributes":{}}`)},
		{name: "v3/no format", tree: v3(`{"node_type":"group","attributes":{}}`)},
		{name: "v3/format 2", tree: v3(`{"zarr_format":2,"node_type":"group","attributes":{}}`)},
		{name: "v2/not JSON", tree: map[string]string{".zgroup": `oops`}},
		{name: "v2/format 3", tree: map[string]string{".zgroup": `{"zarr_format":3}`}},
		{name: "v2/not an object", tree: map[string]string{".zgroup": `[2]`}},
		{name: "v3/consolidated", member: "sub", tree: v3(`{"zarr_format":3,"node_type":"group","attributes":{},
			"consolidated_metadata":{"kind":"inline","must_understand":false,"metadata":{
			"sub":{"zarr_format":4,"node_type":"group","attributes":{}}}}}`)},
		{name: "v2/consolidated", member: "sub", tree: map[string]string{".zgroup": `{"zarr_format":2}`,
			".zmetadata": `{"zarr_consolidated_format":1,"metadata":{".zgroup":{"zarr_format":2},"sub/.zgroup":{"zarr_format":3}}}`}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := storeOf(c.tree)
			g, err := OpenGroup(ctx, s, "", nil)
			if c.member == "" {
				if err == nil {
					t.Errorf("opened a group of format %d", g.ZarrFormat())
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if n, err := g.Member(ctx, c.member); err == nil {
				t.Errorf("opened a member of format %d", n.ZarrFormat())
			}
		})
	}
}

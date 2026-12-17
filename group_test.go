package zarr

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// int16Type is the int16 data type name for a Zarr format.
func int16Type(format int) string {
	if format == 2 {
		return "<i2"
	}
	return "int16"
}

func storeKeys(t *testing.T, s ListableStore) []string {
	t.Helper()
	keys, err := s.List(context.Background(), "")
	if err != nil {
		t.Fatal(err)
	}
	return keys
}

// readOnlyStore hides every method but Get.
type readOnlyStore struct{ Store }

// unlistableStore hides List and ListDir.
type unlistableStore struct{ WritableStore }

func TestGroupMethods(t *testing.T) {
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			ctx := context.Background()
			st := NewMemoryStore()
			root, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"r": 1}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if root.ZarrFormat() != format || root.Path() != "" {
				t.Fatalf("root: format %d, path %q", root.ZarrFormat(), root.Path())
			}
			// Members inherit the parent's format.
			a, err := root.CreateGroup(ctx, "a", GroupSpec{Attributes: map[string]any{"k": "v"}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if a.ZarrFormat() != format || a.Path() != "a" || a.Attributes()["k"] != "v" {
				t.Fatalf("a: format %d, path %q, attributes %v", a.ZarrFormat(), a.Path(), a.Attributes())
			}
			if _, err := a.CreateGroup(ctx, "b", GroupSpec{}, nil); err != nil {
				t.Fatal(err)
			}
			x, err := a.CreateArray(ctx, "x", ArraySpec{Shape: []uint64{2}, DataType: int16Type(format)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if x.ZarrFormat() != format || x.Path() != "a/x" {
				t.Fatalf("a/x: format %d, path %q", x.ZarrFormat(), x.Path())
			}

			b, err := root.OpenGroup(ctx, "a/b")
			if err != nil {
				t.Fatal(err)
			}
			if b.Path() != "a/b" || b.ZarrFormat() != format {
				t.Errorf("a/b: path %q, format %d", b.Path(), b.ZarrFormat())
			}
			if _, err := root.OpenGroup(ctx, "a/x"); err == nil || !strings.Contains(err.Error(), "is an array") {
				t.Errorf("OpenGroup(array) = %v", err)
			}
			if _, err := root.OpenArray(ctx, "a/b"); err == nil || !strings.Contains(err.Error(), "is a group") {
				t.Errorf("OpenArray(group) = %v", err)
			}
			if _, err := root.OpenGroup(ctx, "a/missing"); !errors.Is(err, ErrNotFound) {
				t.Errorf("OpenGroup(missing) = %v", err)
			}
			for _, bad := range []string{"", "/", "a//b", "../a", "a/./b"} {
				if _, err := root.OpenGroup(ctx, bad); err == nil || errors.Is(err, ErrNotFound) {
					t.Errorf("OpenGroup(%q) = %v", bad, err)
				}
			}
			if _, err := a.CreateGroup(ctx, "b", GroupSpec{}, nil); !errors.Is(err, ErrExists) {
				t.Errorf("creating a/b twice: %v", err)
			}
			if _, err := a.CreateArray(ctx, "x", ArraySpec{Shape: []uint64{2}, DataType: int16Type(format)}, nil); !errors.Is(err, ErrExists) {
				t.Errorf("creating a/x twice: %v", err)
			}

			// With consolidated metadata, members (and their members) come
			// from it, and later nodes are not found, as in zarr-python.
			if _, err := ConsolidateMetadata(ctx, st, ""); err != nil {
				t.Fatal(err)
			}
			if _, err := CreateGroup(ctx, st, "a/late", GroupSpec{ZarrFormat: format}, nil); err != nil {
				t.Fatal(err)
			}
			croot, err := OpenGroup(ctx, st, "", nil)
			if err != nil || !croot.Consolidated() {
				t.Fatalf("consolidated root: %v, %v", croot, err)
			}
			ca, err := croot.OpenGroup(ctx, "a")
			if err != nil || !ca.Consolidated() {
				t.Fatalf("consolidated a: %v, %v", ca, err)
			}
			if cb, err := ca.OpenGroup(ctx, "b"); err != nil || cb.Path() != "a/b" {
				t.Errorf("consolidated a/b: %v, %v", cb, err)
			}
			if _, err := ca.OpenArray(ctx, "x"); err != nil {
				t.Errorf("consolidated a/x: %v", err)
			}
			if _, err := ca.OpenGroup(ctx, "late"); !errors.Is(err, ErrNotFound) {
				t.Errorf("a/late, created after consolidating: %v", err)
			}
		})
	}
}

func TestReadOnlyGroup(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	if _, err := CreateArray(ctx, st, "g/x", ArraySpec{Shape: []uint64{2}, DataType: "int16"}, nil); err != nil {
		t.Fatal(err)
	}
	g, err := OpenGroup(ctx, readOnlyStore{st}, "g", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.CreateGroup(ctx, "h", GroupSpec{}, nil); !errors.Is(err, ErrReadOnly) {
		t.Errorf("CreateGroup: %v", err)
	}
	if _, err := g.CreateArray(ctx, "y", ArraySpec{Shape: []uint64{2}, DataType: "int16"}, nil); !errors.Is(err, ErrReadOnly) {
		t.Errorf("CreateArray: %v", err)
	}
	if err := g.SetAttributes(ctx, map[string]any{"a": 1}); !errors.Is(err, ErrReadOnly) {
		t.Errorf("group SetAttributes: %v", err)
	}
	x, err := g.OpenArray(ctx, "x")
	if err != nil {
		t.Fatal(err)
	}
	if err := x.SetAttributes(ctx, map[string]any{"a": 1}); !errors.Is(err, ErrReadOnly) {
		t.Errorf("array SetAttributes: %v", err)
	}
	v, _ := FromSlice([]uint64{2}, []int16{1, 2})
	if err := x.Set(ctx, v); !errors.Is(err, ErrReadOnly) {
		t.Errorf("array Set: %v", err)
	}
	if _, err := g.MemberNames(ctx); err == nil || !strings.Contains(err.Error(), "listable") {
		t.Errorf("MemberNames without listing: %v", err)
	}
	if want := []string{"g/x/zarr.json", "g/zarr.json", "zarr.json"}; !slices.Equal(storeKeys(t, st), want) {
		t.Errorf("store changed: %v", storeKeys(t, st))
	}
}

// TestOverwrite checks creating over existing nodes: refused without
// Overwrite; with it, everything under the path is deleted first, as
// zarr-python does (consistency.TestOverwrite compares the two).
func TestOverwrite(t *testing.T) {
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			ctx := context.Background()
			dt := int16Type(format)
			ow := &CreateOptions{Overwrite: true}
			chunk := "c/0"
			if format == 2 {
				chunk = "0"
			}
			// setup builds g (a group with array x holding data and group
			// sub) and gg, a sibling whose name starts with "g".
			setup := func() *MemoryStore {
				st := NewMemoryStore()
				if _, err := CreateGroup(ctx, st, "g", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"old": true}}, nil); err != nil {
					t.Fatal(err)
				}
				if _, err := CreateGroup(ctx, st, "g/sub", GroupSpec{ZarrFormat: format}, nil); err != nil {
					t.Fatal(err)
				}
				for _, p := range []string{"g/x", "gg"} {
					a, err := CreateArray(ctx, st, p, ArraySpec{ZarrFormat: format, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: dt}, nil)
					if err != nil {
						t.Fatal(err)
					}
					data, _ := FromSlice([]uint64{4}, []int16{1, 2, 3, 4})
					if err := a.Set(ctx, data); err != nil {
						t.Fatal(err)
					}
				}
				return st
			}
			under := func(st *MemoryStore, prefix string) []string {
				var out []string
				for _, k := range storeKeys(t, st) {
					if strings.HasPrefix(k, prefix) {
						out = append(out, k)
					}
				}
				return out
			}
			readAll := func(st Store, p string) []int16 {
				a, err := OpenArray(ctx, st, p, nil)
				if err != nil {
					t.Fatal(err)
				}
				got, err := a.ReadAll(ctx)
				if err != nil {
					t.Fatal(err)
				}
				v, _ := got.Values()
				return v.([]int16)
			}
			groupDocs := []string{"zarr.json"}
			arrayDocs := []string{"zarr.json"}
			if format == 2 {
				groupDocs = []string{".zattrs", ".zgroup"}
				arrayDocs = []string{".zarray", ".zattrs"}
			}
			prefixed := func(p string, names []string) []string {
				out := make([]string, len(names))
				for i, n := range names {
					out[i] = p + "/" + n
				}
				return out
			}

			t.Run("refused", func(t *testing.T) {
				st := setup()
				before := storeKeys(t, st)
				if _, err := CreateGroup(ctx, st, "g", GroupSpec{ZarrFormat: format}, nil); !errors.Is(err, ErrExists) {
					t.Errorf("group over group: %v", err)
				}
				if _, err := CreateArray(ctx, st, "g/x", ArraySpec{ZarrFormat: format, Shape: []uint64{1}, DataType: dt}, &CreateOptions{}); !errors.Is(err, ErrExists) {
					t.Errorf("array over array: %v", err)
				}
				if !slices.Equal(storeKeys(t, st), before) {
					t.Errorf("store changed: %v", storeKeys(t, st))
				}
			})
			t.Run("group", func(t *testing.T) {
				st := setup()
				gg := under(st, "gg/")
				g, err := CreateGroup(ctx, st, "g", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"new": true}}, ow)
				if err != nil {
					t.Fatal(err)
				}
				if g.Attributes()["old"] != nil || g.Attributes()["new"] != true {
					t.Errorf("attributes = %v", g.Attributes())
				}
				if got := under(st, "g/"); !slices.Equal(got, prefixed("g", groupDocs)) {
					t.Errorf("g/ holds %v", got)
				}
				if !slices.Equal(under(st, "gg/"), gg) || !slices.Equal(readAll(st, "gg"), []int16{1, 2, 3, 4}) {
					t.Errorf("sibling gg changed: %v", under(st, "gg/"))
				}
			})
			t.Run("array", func(t *testing.T) {
				st := setup()
				if _, err := CreateArray(ctx, st, "g/x", ArraySpec{ZarrFormat: format, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: dt}, ow); err != nil {
					t.Fatal(err)
				}
				if got := under(st, "g/x/"); !slices.Equal(got, prefixed("g/x", arrayDocs)) {
					t.Errorf("g/x/ holds %v", got)
				}
				if got := readAll(st, "g/x"); !slices.Equal(got, []int16{0, 0, 0, 0}) {
					t.Errorf("new array reads %v", got)
				}
			})
			// Chunks left under a path without metadata would otherwise
			// become the new array's data.
			t.Run("stale chunks", func(t *testing.T) {
				st := setup()
				for _, n := range arrayDocs {
					st.Delete(ctx, "g/x/"+n)
				}
				if _, ok, _ := st.Get(ctx, "g/x/"+chunk, ByteRange{}); !ok {
					t.Fatalf("no chunk g/x/%s", chunk)
				}
				if _, err := CreateArray(ctx, st, "g/x", ArraySpec{ZarrFormat: format, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: dt}, ow); err != nil {
					t.Fatal(err)
				}
				if got := readAll(st, "g/x"); !slices.Equal(got, []int16{0, 0, 0, 0}) {
					t.Errorf("new array reads %v", got)
				}
				if got := under(st, "g/x/"); !slices.Equal(got, prefixed("g/x", arrayDocs)) {
					t.Errorf("g/x/ holds %v", got)
				}
			})
			// Metadata that cannot be read is overwritten, but refused
			// without Overwrite.
			t.Run("unreadable", func(t *testing.T) {
				st := setup()
				st.Set(ctx, "bad/zarr.json", []byte("{not json"))
				if _, err := CreateGroup(ctx, st, "bad", GroupSpec{ZarrFormat: format}, nil); err == nil {
					t.Error("created over unreadable metadata")
				}
				if _, err := CreateGroup(ctx, st, "bad", GroupSpec{ZarrFormat: format}, ow); err != nil {
					t.Error(err)
				}
			})
			// A path inside an array is refused before anything is deleted
			// (zarr-python 3.4.2 deletes the chunks below it first).
			t.Run("inside array", func(t *testing.T) {
				st := setup()
				before := storeKeys(t, st)
				for _, p := range []string{"g/x/" + chunk, "g/x/c"} {
					if _, err := CreateGroup(ctx, st, p, GroupSpec{ZarrFormat: format}, ow); err == nil || !strings.Contains(err.Error(), "inside array") {
						t.Errorf("group at %s: %v", p, err)
					}
				}
				if !slices.Equal(storeKeys(t, st), before) || !slices.Equal(readAll(st, "g/x"), []int16{1, 2, 3, 4}) {
					t.Errorf("store changed: %v", storeKeys(t, st))
				}
			})
			t.Run("root", func(t *testing.T) {
				st := setup()
				if _, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: format}, ow); err != nil {
					t.Fatal(err)
				}
				if got := storeKeys(t, st); !slices.Equal(got, groupDocs) {
					t.Errorf("store holds %v", got)
				}
			})
			// A store that cannot list shows only a node's metadata, so
			// creating over a node fails before anything is deleted; deleting
			// the metadata alone would leave the chunks to the new node.
			// Where no node is, Overwrite creates as without it.
			t.Run("unlistable", func(t *testing.T) {
				st := setup()
				st.Set(ctx, "bad/zarr.json", []byte("{not json"))
				before := storeKeys(t, st)
				u := unlistableStore{st}
				if _, err := CreateGroup(ctx, u, "g", GroupSpec{ZarrFormat: format}, ow); !errors.Is(err, ErrExists) {
					t.Errorf("group over group: %v", err)
				}
				if _, err := CreateArray(ctx, u, "g/x", ArraySpec{ZarrFormat: format, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: dt}, ow); !errors.Is(err, ErrExists) {
					t.Errorf("array over array: %v", err)
				}
				if _, err := CreateGroup(ctx, u, "bad", GroupSpec{ZarrFormat: format}, ow); err == nil || errors.Is(err, ErrExists) {
					t.Errorf("group over unreadable metadata: %v", err)
				}
				if !slices.Equal(storeKeys(t, st), before) || !slices.Equal(readAll(st, "g/x"), []int16{1, 2, 3, 4}) {
					t.Errorf("store changed: %v", storeKeys(t, st))
				}
				if _, err := CreateArray(ctx, u, "g/y", ArraySpec{ZarrFormat: format, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: dt}, ow); err != nil {
					t.Fatal(err)
				}
				if got := under(st, "g/y/"); !slices.Equal(got, prefixed("g/y", arrayDocs)) {
					t.Errorf("g/y/ holds %v", got)
				}
			})
		})
	}
}

// mixedTree builds a hierarchy whose root has Zarr format f, with members
// of format f, nodes of the other format (an array, and a group holding
// one of each format), and at "both" an array of each format.
func mixedTree(t *testing.T, s WritableStore, f int) {
	t.Helper()
	ctx := context.Background()
	o := 5 - f
	arr := func(format int, shape ...uint64) ArraySpec {
		return ArraySpec{ZarrFormat: format, Shape: shape, DataType: int16Type(format), Attributes: map[string]any{"format": format}}
	}
	steps := []func() error{
		func() error { _, err := CreateGroup(ctx, s, "", GroupSpec{ZarrFormat: f}, nil); return err },
		func() error { _, err := CreateArray(ctx, s, "same_a", arr(f, 2), nil); return err },
		func() error { _, err := CreateArray(ctx, s, "same_g/x", arr(f, 2), nil); return err },
		func() error { _, err := CreateArray(ctx, s, "other_a", arr(o, 2), nil); return err },
		func() error { _, err := CreateArray(ctx, s, "other_g/y", arr(o, 2), nil); return err },
		func() error { _, err := CreateArray(ctx, s, "other_g/z", arr(f, 2), nil); return err },
		func() error { _, err := CreateArray(ctx, s, "both", arr(f, 2), nil); return err },
		func() error {
			docs, err := arr(o, 3).Documents()
			for name, doc := range docs {
				if err == nil {
					err = s.Set(ctx, "both/"+name, doc)
				}
			}
			return err
		},
	}
	for _, step := range steps {
		if err := step(); err != nil {
			t.Fatal(err)
		}
	}
}

// A group's members are the nodes of its Zarr format, as in zarr-python
// (3.4.2): a Zarr v3 group does not see Zarr v2 nodes below it, nor the
// reverse. Consolidating a Zarr v3 group with a Zarr v2 array used to
// write metadata that could not be read back.
func TestMixedFormats(t *testing.T) {
	ctx := context.Background()
	for _, f := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", f), func(t *testing.T) {
			s := NewMemoryStore()
			mixedTree(t, s, f)
			walk := func(consolidated bool) {
				t.Helper()
				root, err := OpenGroup(ctx, s, "", nil)
				if err != nil {
					t.Fatal(err)
				}
				if root.Consolidated() != consolidated {
					t.Fatalf("consolidated = %v", root.Consolidated())
				}
				var seen []string
				err = root.Walk(ctx, func(rel string, n Node) error {
					seen = append(seen, fmt.Sprintf("%s v%d %v", rel, n.ZarrFormat(), n.Attributes()["format"]))
					return nil
				})
				want := fmt.Sprintf("[both v%[1]d %[1]d same_a v%[1]d %[1]d same_g v%[1]d <nil> same_g/x v%[1]d %[1]d]", f)
				if err != nil || fmt.Sprint(seen) != want {
					t.Errorf("Walk = %v, %v\nwant %s", seen, err, want)
				}
				for _, name := range []string{"other_a", "other_g", "other_g/y"} {
					if n, err := root.Member(ctx, name); !errors.Is(err, ErrNotFound) {
						t.Errorf("Member(%s) = %v, %v", name, n, err)
					}
				}
				// A path below the group is read in its format, whatever
				// lies between, but consolidating did not go through
				// other_g.
				if n, err := root.Member(ctx, "other_g/z"); consolidated != errors.Is(err, ErrNotFound) || err == nil && n.ZarrFormat() != f {
					t.Errorf("Member(other_g/z) = %v, %v", n, err)
				}
				if a, err := root.OpenArray(ctx, "both"); err != nil || a.ZarrFormat() != f {
					t.Errorf("OpenArray(both) = %v, %v", a, err)
				}
			}
			walk(false)
			// Open finds either format; Zarr v3 wins.
			for name, format := range map[string]int{"other_a": 5 - f, "other_g/y": 5 - f, "other_g/z": f, "both": 3} {
				if n, err := Open(ctx, s, name, nil); err != nil || n.ZarrFormat() != format {
					t.Errorf("Open(%s) = %v, %v", name, n, err)
				}
			}
			if _, err := ConsolidateMetadata(ctx, s, ""); err != nil {
				t.Fatal(err)
			}
			walk(true)
		})
	}
}

// dirStore is a MemoryStore with a DeleteDir of its own, which records the
// paths it is called with and deletes only their zarr.json, so that a test
// can tell what cleared a path.
type dirStore struct {
	*MemoryStore
	dirs    []string
	deletes int
}

func (s *dirStore) Delete(ctx context.Context, key string) error {
	s.deletes++
	return s.MemoryStore.Delete(ctx, key)
}

func (s *dirStore) DeleteDir(ctx context.Context, prefix string) error {
	s.dirs = append(s.dirs, prefix)
	return s.MemoryStore.Delete(ctx, joinKey(prefix, "zarr.json"))
}

// TestOverwriteDeleteDir checks that Overwrite clears the path with the
// store's own DeleteDir, once and in place of deleting keys, as
// zarr-python calls a store's delete_dir, and only once the creation has
// been checked.
func TestOverwriteDeleteDir(t *testing.T) {
	ctx := context.Background()
	st := &dirStore{MemoryStore: NewMemoryStore()}
	ow := &CreateOptions{Overwrite: true}
	spec := ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "int16"}
	a, err := CreateArray(ctx, st, "g/x", spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := FromSlice([]uint64{4}, []int16{1, 2, 3, 4})
	if err := a.Set(ctx, data); err != nil {
		t.Fatal(err)
	}
	if _, err := CreateArray(ctx, st, "arr", spec, nil); err != nil {
		t.Fatal(err)
	}

	st.dirs, st.deletes = nil, 0
	if _, err := CreateGroup(ctx, st, "g/x", GroupSpec{}, ow); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(st.dirs, []string{"g/x"}) || st.deletes != 0 {
		t.Errorf("overwriting g/x: DeleteDir(%q) and %d deletes, want DeleteDir(\"g/x\") alone", st.dirs, st.deletes)
	}
	if _, ok, err := st.Get(ctx, "g/x/c/0", ByteRange{}); !ok || err != nil {
		t.Errorf("a chunk the store's DeleteDir kept is gone: %v, %v", ok, err)
	}
	if _, err := OpenGroup(ctx, st, "g/x", nil); err != nil {
		t.Errorf("the new group: %v", err)
	}

	// Refused before anything is deleted.
	st.dirs = nil
	if _, err := CreateGroup(ctx, st, "arr/inner", GroupSpec{}, ow); err == nil {
		t.Error("a group inside an array was created")
	}
	if _, err := CreateArray(ctx, st, "arr", ArraySpec{Shape: []uint64{4}, DataType: "nope"}, ow); err == nil {
		t.Error("an array of an unknown data type was created")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := CreateGroup(cancelled, st, "arr", GroupSpec{}, ow); !errors.Is(err, context.Canceled) {
		t.Errorf("creating with a cancelled context: %v", err)
	}
	if len(st.dirs) != 0 {
		t.Errorf("refused creations called DeleteDir(%q)", st.dirs)
	}

	// A store with DeleteDir need not list: DeleteDir clears the path.
	st.dirs = nil
	if _, err := CreateArray(ctx, unlistableDirStore{st}, "arr", spec, ow); err != nil {
		t.Errorf("overwriting arr without listing: %v", err)
	}
	if !slices.Equal(st.dirs, []string{"arr"}) {
		t.Errorf("overwriting arr without listing: DeleteDir(%q)", st.dirs)
	}

	st.dirs = nil
	if _, err := CreateArray(ctx, st, "", spec, ow); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(st.dirs, []string{""}) {
		t.Errorf("overwriting the root: DeleteDir(%q), want DeleteDir(\"\")", st.dirs)
	}
}

// unlistableDirStore hides List and ListDir, whose methods here have
// other signatures and shadow the dirStore's, but keeps DeleteDir.
type unlistableDirStore struct{ *dirStore }

func (unlistableDirStore) List()    {}
func (unlistableDirStore) ListDir() {}

// A file beside a group's nodes, such as a README.txt, has no Zarr
// metadata: listing members skips it, opening it finds no node, and
// consolidating leaves it out, in every store and both formats. In a
// directory, looking for documents below the file fails with "not a
// directory", which means no node is there.
func TestSiblingFiles(t *testing.T) {
	ctx := context.Background()
	files := []string{"README.txt", "g/notes.txt"}
	check := func(t *testing.T, name string, s Store, consolidated bool) {
		t.Helper()
		root, err := OpenGroup(ctx, s, "", nil)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		var keys []string
		for k, e := range root.consolidated {
			if e.doc != nil {
				keys = append(keys, k)
			}
		}
		slices.Sort(keys)
		var want []string
		if consolidated {
			want = []string{"g", "g/a"}
		}
		if (root.consolidated != nil) != consolidated || !slices.Equal(keys, want) {
			t.Errorf("%s: consolidated metadata %v listing %v, want %v", name, root.consolidated != nil, keys, want)
		}
		if names, err := root.MemberNames(ctx); err != nil || !slices.Equal(names, []string{"g"}) {
			t.Errorf("%s: members %v, %v", name, names, err)
		}
		if members, err := root.Members(ctx); err != nil || len(members) != 1 {
			t.Errorf("%s: opened members %v, %v", name, members, err)
		}
		g, err := OpenGroup(ctx, s, "g", nil)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if names, err := g.MemberNames(ctx); err != nil || !slices.Equal(names, []string{"a"}) {
			t.Errorf("%s: members of g %v, %v", name, names, err)
		}
		for _, p := range append(files, "README.txt/x") {
			if _, err := Open(ctx, s, p, nil); !errors.Is(err, ErrNotFound) {
				t.Errorf("%s: opening %s: %v", name, p, err)
			}
		}
	}
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			dir := t.TempDir()
			local := NewLocalStore(dir)
			_, err := CreateGroup(ctx, local, "", GroupSpec{ZarrFormat: format}, nil)
			must(t, err)
			_, err = CreateArray(ctx, local, "g/a", ArraySpec{ZarrFormat: format, Shape: []uint64{2}, DataType: "int8"}, nil)
			must(t, err)
			for _, f := range files {
				must(t, os.WriteFile(filepath.Join(dir, filepath.FromSlash(f)), []byte("text"), 0o644))
			}
			// The same keys in a memory store and in zip archives, one to
			// read and one to consolidate.
			mem := NewMemoryStore()
			zpaths := []string{filepath.Join(t.TempDir(), "read.zip"), filepath.Join(t.TempDir(), "consolidated.zip")}
			var zips []*ZipStore
			for _, zpath := range zpaths {
				z, err := CreateZipStore(zpath)
				must(t, err)
				zips = append(zips, z)
			}
			for _, k := range storeKeys(t, local) {
				v, _, err := local.Get(ctx, k, ByteRange{})
				must(t, err)
				for _, s := range []WritableStore{mem, zips[0], zips[1]} {
					must(t, s.Set(ctx, k, v))
				}
			}
			must(t, zips[0].Close())
			openZip := func(zpath string) *ZipStore {
				z, err := OpenZipStore(zpath)
				must(t, err)
				t.Cleanup(func() { z.Close() })
				return z
			}
			check(t, "local", local, false)
			check(t, "fs", NewFSStore(os.DirFS(dir)), false)
			check(t, "memory", mem, false)
			check(t, "zip", openZip(zpaths[0]), false)

			for name, s := range map[string]WritableStore{"local": local, "memory": mem, "zip": zips[1]} {
				if _, err := ConsolidateMetadata(ctx, s, ""); err != nil {
					t.Errorf("%s: consolidating: %v", name, err)
				}
			}
			must(t, zips[1].Close())
			check(t, "local consolidated", local, true)
			check(t, "fs consolidated", NewFSStore(os.DirFS(dir)), true)
			check(t, "memory consolidated", mem, true)
			check(t, "zip consolidated", openZip(zpaths[1]), true)
			for _, f := range files {
				if b, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(f))); err != nil || string(b) != "text" {
					t.Errorf("%s after consolidating: %q, %v", f, b, err)
				}
			}
		})
	}
}

// slowGets delays every Get by a millisecond, as stores with latency do,
// which widens the time between a node's checks and its writes.
type slowGets struct{ WritableStore }

func (s slowGets) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	time.Sleep(time.Millisecond)
	return s.WritableStore.Get(ctx, key, r)
}

func (s slowGets) SetIfNotExists(ctx context.Context, key string, value []byte) error {
	return s.WritableStore.(SetIfNotExister).SetIfNotExists(ctx, key, value)
}

// Creating a node keeps a parent group that another caller creates at the
// same time, attributes and all, on the stores that can store a key only
// where it is absent (#52).
func TestCreateKeepsParentCreatedMeanwhile(t *testing.T) {
	ctx := context.Background()
	for name, newStore := range map[string]func() WritableStore{
		"MemoryStore": func() WritableStore { return slowGets{NewMemoryStore()} },
		"LocalStore":  func() WritableStore { return slowGets{NewLocalStore(t.TempDir())} },
	} {
		for _, format := range []int{3, 2} {
			t.Run(fmt.Sprintf("%s v%d", name, format), func(t *testing.T) {
				created, lost := 0, 0
				for range 20 {
					s := newStore()
					var arrErr, grpErr error
					var wg sync.WaitGroup
					wg.Go(func() {
						_, arrErr = CreateArray(ctx, s, "a/x", ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2}, DataType: int16Type(format), ZarrFormat: format}, nil)
					})
					wg.Go(func() {
						_, grpErr = CreateGroup(ctx, s, "a", GroupSpec{Attributes: map[string]any{"title": "kept?"}, ZarrFormat: format}, nil)
					})
					wg.Wait()
					if arrErr != nil {
						t.Fatal(arrErr)
					}
					if errors.Is(grpErr, ErrExists) {
						continue // the parent was created first
					} else if grpErr != nil {
						t.Fatal(grpErr)
					}
					created++
					g, err := OpenGroup(ctx, s, "a", nil)
					if err != nil {
						t.Fatal(err)
					}
					if g.Attributes()["title"] != "kept?" {
						lost++
					}
				}
				if lost > 0 || created == 0 {
					t.Errorf("CreateGroup returned nil %d times, and its attributes were lost in %d", created, lost)
				}
			})
		}
	}
}

// getCounter counts a store's reads.
type getCounter struct {
	*MemoryStore
	mu   sync.Mutex
	gets map[string]int // by key
}

func newGetCounter() *getCounter {
	return &getCounter{MemoryStore: NewMemoryStore(), gets: map[string]int{}}
}

func (s *getCounter) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	s.mu.Lock()
	s.gets[key]++
	s.mu.Unlock()
	return s.MemoryStore.Get(ctx, key, r)
}

// take returns the number of reads since the last call, and how many of
// them read .zmetadata.
func (s *getCounter) take() (all, zmetadata int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for k, n := range s.gets {
		all += n
		if strings.HasSuffix(k, ".zmetadata") {
			zmetadata += n
		}
	}
	clear(s.gets)
	return all, zmetadata
}

// Listing a group reads each child's metadata once. Groups below a group
// opened with consolidated metadata, or being consolidated, don't read
// their own consolidated metadata, which is replaced or ignored.
func TestMemberReads(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		format int
		docs   int // documents of an array: zarr.json; .zattrs and .zarray
	}{{3, 1}, {2, 2}} {
		t.Run(fmt.Sprintf("v%d", tc.format), func(t *testing.T) {
			// 100 arrays in a group.
			st := newGetCounter()
			_, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: tc.format}, nil)
			must(t, err)
			for i := range 100 {
				_, err := CreateArray(ctx, st, fmt.Sprintf("a%02d", i), ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2},
					DataType: int16Type(tc.format), ZarrFormat: tc.format}, nil)
				must(t, err)
			}
			root, err := OpenGroup(ctx, st, "", nil)
			must(t, err)
			st.take()
			members, err := root.Members(ctx)
			must(t, err)
			if n, _ := st.take(); len(members) != 100 || n != 100*tc.docs {
				t.Errorf("Members: %d members, %d reads; want 100, %d", len(members), n, 100*tc.docs)
			}
			// Each array's documents once, and the root's twice, to
			// consolidate and to reopen: zarr.json, then for v2 .zattrs,
			// .zarray and .zgroup, and .zmetadata when reopened.
			root, err = ConsolidateMetadata(ctx, st, "")
			must(t, err)
			want := 100*tc.docs + 2
			if tc.format == 2 {
				want = 100*tc.docs + 2*4 + 1
			}
			if n, _ := st.take(); n != want {
				t.Errorf("ConsolidateMetadata: %d reads, want %d", n, want)
			}
			if members, err := root.Members(ctx); err != nil || len(members) != 100 {
				t.Fatalf("Members of the consolidated group: %d, %v", len(members), err)
			}
			if n, _ := st.take(); n != 0 {
				t.Errorf("Members of the consolidated group: %d reads", n)
			}

			// An array two groups down.
			st = newGetCounter()
			_, err = CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: tc.format}, nil)
			must(t, err)
			_, err = CreateArray(ctx, st, "g/h/x", ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2},
				DataType: int16Type(tc.format), ZarrFormat: tc.format}, nil)
			must(t, err)
			st.take()
			root, err = ConsolidateMetadata(ctx, st, "")
			must(t, err)
			if _, zm := st.take(); zm != 3-tc.format {
				t.Errorf("ConsolidateMetadata read .zmetadata %d times, want %d (the root's, reopening it)", zm, 3-tc.format)
			}
			var walked []string
			must(t, root.Walk(ctx, func(rel string, _ Node) error { walked = append(walked, rel); return nil }))
			if n, _ := st.take(); n != 0 || !slices.Equal(walked, []string{"g", "g/h", "g/h/x"}) {
				t.Errorf("Walk with consolidated metadata: %v, %d reads", walked, n)
			}
		})
	}
}

func BenchmarkMembers(b *testing.B) {
	ctx := context.Background()
	for _, format := range []int{3, 2} {
		st := NewMemoryStore()
		if _, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: format}, nil); err != nil {
			b.Fatal(err)
		}
		for i := range 100 {
			if _, err := CreateArray(ctx, st, fmt.Sprintf("a%02d", i), ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2},
				DataType: int16Type(format), ZarrFormat: format}, nil); err != nil {
				b.Fatal(err)
			}
		}
		root, err := OpenGroup(ctx, st, "", nil)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("v%d/100-arrays", format), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := root.Members(ctx); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	// Walking consolidated metadata of 100 groups of 20 arrays derives
	// each group's view from its parent's.
	st := NewMemoryStore()
	for g := range 100 {
		for i := range 20 {
			if _, err := CreateArray(ctx, st, fmt.Sprintf("g%02d/a%02d", g, i), ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{2}, DataType: "int16"}, nil); err != nil {
				b.Fatal(err)
			}
		}
	}
	root, err := ConsolidateMetadata(ctx, st, "")
	if err != nil {
		b.Fatal(err)
	}
	b.Run("v3/consolidated-walk-100x20", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if err := root.Walk(ctx, func(string, Node) error { return nil }); err != nil {
				b.Fatal(err)
			}
		}
	})
}

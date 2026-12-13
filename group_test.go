package zarr

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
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
			// Without listing, only the node's metadata can be deleted.
			t.Run("unlistable", func(t *testing.T) {
				st := setup()
				if _, err := CreateGroup(ctx, unlistableStore{st}, "g", GroupSpec{ZarrFormat: format}, ow); err != nil {
					t.Fatal(err)
				}
				if got := under(st, "g/x/"); !slices.Contains(got, "g/x/"+chunk) {
					t.Errorf("g/x/ holds %v", got)
				}
			})
		})
	}
}

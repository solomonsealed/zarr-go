package consistency

import (
	"archive/zip"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// hierarchyData is written to arrays of the test hierarchy, so that
// stores hold chunks.
var hierarchyData = []struct {
	path   string
	shape  []uint64
	values []int16
}{
	{"A/x", []uint64{4}, []int16{1, -2, 3, 400}},
	{"A/sub/y", []uint64{2, 3}, []int16{5, 6, 7, 8, 9, -10}},
}

// writeAll writes every element of the array at path, with zarr-python
// in dir if o is set, else with Go in store.
func writeAll(t *testing.T, o *oracle, dir string, store zarr.Store, path string, shape []uint64, values []int16) {
	t.Helper()
	data, err := zarr.FromSlice(shape, values)
	if err != nil {
		t.Fatal(err)
	}
	if o != nil {
		sel := selection{Kind: "basic"}
		for range shape {
			sel.Items = append(sel.Items, slc(nil, nil, nil))
		}
		if err := o.call("write", map[string]any{"store": dir, "path": path, "selection": sel, "data": toWire(data)}, nil); err != nil {
			t.Fatalf("python writing %s: %v", path, err)
		}
		return
	}
	ctx := context.Background()
	a, err := zarr.OpenArray(ctx, store, path, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Set(ctx, data); err != nil {
		t.Fatalf("go writing %s: %v", path, err)
	}
}

// TestOverwrite creates nodes over existing ones, and over files without
// Zarr metadata, with overwrite on in both implementations, and compares
// the stores after each step: everything under the path is replaced.
func TestOverwrite(t *testing.T) {
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			o := pythonOracle(t)
			ctx := context.Background()
			py, gd := t.TempDir(), t.TempDir()
			buildHierarchy(t, o, py, format)
			buildHierarchy(t, nil, gd, format)
			for _, d := range hierarchyData {
				writeAll(t, o, py, nil, d.path, d.shape, d.values)
				writeAll(t, nil, "", zarr.NewLocalStore(gd), d.path, d.shape, d.values)
			}
			for _, dir := range []string{py, gd} {
				for _, f := range []string{"loose/c/0", "loose/notes.txt"} {
					os.MkdirAll(filepath.Join(dir, filepath.Dir(f)), 0o755)
					if err := os.WriteFile(filepath.Join(dir, f), []byte("stale"), 0o644); err != nil {
						t.Fatal(err)
					}
				}
			}
			compareDirs(t, py, gd, "before")

			arr := hierarchyCase(Case{Shape: []uint64{3}, Chunks: []uint64{2}, Attributes: map[string]any{"new": true}}, format)
			for _, step := range []struct {
				name  string
				path  string
				array bool
			}{
				{"group over a group with members", "A", false},
				{"group over an array", "z", false},
				{"array over a group", "b", true},
				{"array over files without metadata", "loose", true},
				{"array over an array", "implicit/deep/w", true},
				{"group over the root", "", false},
			} {
				attrs := map[string]any{"step": step.name}
				gs := zarr.NewLocalStore(gd)
				ow := &zarr.CreateOptions{Overwrite: true}
				if step.array {
					if err := o.call("create", map[string]any{"store": py, "path": step.path, "case": arr, "overwrite": true}, nil); err != nil {
						t.Fatalf("%s: python: %v", step.name, err)
					}
					spec, err := arr.goSpec()
					if err != nil {
						t.Fatal(err)
					}
					if _, err := zarr.CreateArray(ctx, gs, step.path, spec, ow); err != nil {
						t.Fatalf("%s: go: %v", step.name, err)
					}
				} else {
					if err := o.call("create_group", map[string]any{"store": py, "path": step.path, "zarr_format": format, "attributes": attrs}, nil); err != nil {
						t.Fatalf("%s: python: %v", step.name, err)
					}
					if _, err := zarr.CreateGroup(ctx, gs, step.path, zarr.GroupSpec{ZarrFormat: format, Attributes: attrs}, ow); err != nil {
						t.Fatalf("%s: go: %v", step.name, err)
					}
				}
				compareDirs(t, py, gd, step.name)
			}
		})
	}
}

// TestZipStores checks that each implementation reads the zip archives
// the other writes: zarr-python's ZipStore writes the test hierarchy,
// Go's CreateZipStore writes the same, and both are listed and read by
// both.
func TestZipStores(t *testing.T) {
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			o := pythonOracle(t)
			ctx := context.Background()
			tmp := t.TempDir()
			py := filepath.Join(tmp, "py")
			buildHierarchy(t, o, py, format)
			for _, d := range hierarchyData {
				writeAll(t, o, py, nil, d.path, d.shape, d.values)
			}
			pyZip := filepath.Join(tmp, "py.zip")
			if err := o.call("zip_store", map[string]any{"src": py, "dst": pyZip}, nil); err != nil {
				t.Fatal(err)
			}
			goZip := filepath.Join(tmp, "go.zip")
			zs, err := zarr.CreateZipStore(goZip)
			if err != nil {
				t.Fatal(err)
			}
			buildHierarchyIn(t, zs, format)
			for _, d := range hierarchyData {
				writeAll(t, nil, "", zs, d.path, d.shape, d.values)
			}
			if err := zs.Close(); err != nil {
				t.Fatal(err)
			}

			// Both archives hold the same entries, uncompressed.
			if pe, ge := zipEntries(t, pyZip), zipEntries(t, goZip); !slices.Equal(pe, ge) {
				t.Fatalf("archive entries differ:\npython: %v\ngo:     %v", pe, ge)
			}

			want := pyListing(t, o, py, false)
			if got := pyListing(t, o, goZip, false); got != want {
				t.Errorf("python lists go's archive differently:\ndirectory: %s\narchive:   %s", want, got)
			}
			zr, err := zarr.OpenZipStore(pyZip)
			if err != nil {
				t.Fatal(err)
			}
			defer zr.Close()
			if got := goListingOf(t, zr, false); got != want {
				t.Errorf("go lists python's archive differently:\npython: %s\ngo:     %s", want, got)
			}

			for _, a := range hierarchyArrays {
				var pw, pg wireArray
				if err := o.call("read_all", map[string]any{"store": py, "path": a.path}, &pw); err != nil {
					t.Fatal(err)
				}
				if err := o.call("read_all", map[string]any{"store": goZip, "path": a.path}, &pg); err != nil {
					t.Fatalf("python reading %s from go's archive: %v", a.path, err)
				}
				arr, err := zarr.OpenArray(ctx, zr, a.path, nil)
				if err != nil {
					t.Fatalf("go opening %s in python's archive: %v", a.path, err)
				}
				want, err := fromWire(pw, arr.DataType())
				if err != nil {
					t.Fatal(err)
				}
				fromGo, err := fromWire(pg, arr.DataType())
				if err != nil {
					t.Fatal(err)
				}
				got, err := arr.ReadAll(ctx)
				if err != nil {
					t.Fatalf("go reading %s from python's archive: %v", a.path, err)
				}
				if err := sameArray(want, fromGo); err != nil {
					t.Errorf("%s: python reads go's archive differently: %v", a.path, err)
				}
				if err := sameArray(want, got); err != nil {
					t.Errorf("%s: go reads python's archive differently: %v", a.path, err)
				}
			}
		})
	}
}

// zipEntries lists an archive's entry names, failing on compressed
// entries.
func zipEntries(t *testing.T, path string) []string {
	t.Helper()
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	var names []string
	for _, f := range zr.File {
		if f.Method != zip.Store {
			t.Errorf("%s: %s is compressed (method %d)", filepath.Base(path), f.Name, f.Method)
		}
		names = append(names, f.Name)
	}
	slices.Sort(names)
	return names
}

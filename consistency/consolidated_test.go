package consistency

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// handleStep is a change made through a handle opened from the root
// group's consolidated metadata, which each step opens again: a write of
// data (of shape dataShape, at sel), an append of data along axis 0, a
// resize to shape, or attributes added to the node's.
type handleStep struct {
	op        string // "write", "append", "resize" or "attributes"
	path      string
	sel       selection
	dataShape []uint64
	data      []int16
	shape     []uint64
	attrs     map[string]any
}

func (s handleStep) String() string { return s.op + " " + s.path }

// handleSteps change the arrays and groups of the test hierarchy (see
// hierarchy_test.go). New attribute keys sort after the existing ones,
// since Go writes attributes from maps with sorted keys.
var handleSteps = []handleStep{
	{op: "write", path: "A/x", sel: selection{Kind: "orthogonal"}, dataShape: []uint64{4}, data: []int16{1, -2, 3, -4}},
	{op: "write", path: "A/sub/y", sel: selection{Kind: "basic", Items: []dimItem{slc(nil, nil, nil), slc(ptr(1), nil, nil)}}, dataShape: []uint64{2, 2}, data: []int16{5, 6, 7, 8}},
	{op: "attributes", path: "A/x", attrs: map[string]any{"units": "C"}},
	{op: "resize", path: "A/x", shape: []uint64{6}},
	{op: "resize", path: "A/sub/y", shape: []uint64{1, 3}},
	{op: "append", path: "implicit/deep/w", dataShape: []uint64{3}, data: []int16{9, 10, 11}},
	// The snapshot still gives w 5 elements, so this appends at index 5
	// again, shrinking w to 6.
	{op: "append", path: "implicit/deep/w", dataShape: []uint64{1}, data: []int16{12}},
	{op: "write", path: "z", sel: selection{Kind: "basic"}, dataShape: []uint64{}, data: []int16{13}},
	{op: "attributes", path: "A", attrs: map[string]any{"c": 3}},
	{op: "attributes", path: "A/sub", attrs: map[string]any{"new": true}},
	{op: "attributes", path: "", attrs: map[string]any{"zz": []any{1, "x"}}},
}

func (s handleStep) ndarray(t *testing.T) *zarr.NDArray {
	t.Helper()
	n, err := zarr.FromSlice(s.dataShape, s.data)
	must(t, err)
	return n
}

// applyGo makes the change with Go, through a handle opened from the
// consolidated metadata of the hierarchy in store.
func (s handleStep) applyGo(t *testing.T, store zarr.WritableStore) error {
	t.Helper()
	ctx := context.Background()
	root, err := zarr.OpenGroup(ctx, store, "", nil)
	if err != nil {
		return err
	}
	if !root.Consolidated() {
		t.Fatal("go: the root has no consolidated metadata")
	}
	if s.op == "attributes" {
		var n zarr.Node = root
		if s.path != "" {
			if n, err = root.Member(ctx, s.path); err != nil {
				return err
			}
		}
		attrs := n.Attributes()
		for k, v := range s.attrs {
			attrs[k] = v
		}
		if g, ok := n.(*zarr.Group); ok {
			return g.SetAttributes(ctx, attrs)
		}
		return n.(*zarr.Array).SetAttributes(ctx, attrs)
	}
	a, err := root.OpenArray(ctx, s.path)
	if err != nil {
		return err
	}
	switch s.op {
	case "write":
		return s.sel.set(ctx, a, s.ndarray(t))
	case "append":
		return a.Append(ctx, s.ndarray(t), 0)
	case "resize":
		return a.Resize(ctx, s.shape)
	}
	return fmt.Errorf("unknown step %s", s.op)
}

// applyPython makes the change with zarr-python, through a handle opened
// from the consolidated metadata of the hierarchy in dir.
func (s handleStep) applyPython(t *testing.T, o *oracle, dir string) error {
	t.Helper()
	req := map[string]any{"store": dir, "path": s.path, "consolidated": true}
	switch s.op {
	case "write":
		req["selection"], req["data"] = s.sel, toWire(s.ndarray(t))
		return o.call("write", req, nil)
	case "append":
		req["data"] = toWire(s.ndarray(t))
		return o.call("append", req, nil)
	case "resize":
		req["shape"] = s.shape
		return o.call("resize", req, nil)
	case "attributes":
		req["attributes"] = s.attrs
		return o.call("update_attributes", req, nil)
	}
	return fmt.Errorf("unknown step %s", s.op)
}

// buildConsolidated builds the test hierarchy with Go (o == nil) or
// zarr-python and consolidates its metadata.
func buildConsolidated(t *testing.T, o *oracle, dir string, format int) {
	t.Helper()
	buildHierarchy(t, o, dir, format)
	if o != nil {
		must(t, o.call("consolidate", map[string]any{"store": dir}, nil))
		return
	}
	_, err := zarr.ConsolidateMetadata(context.Background(), zarr.NewLocalStore(dir), "")
	must(t, err)
}

// goReadAll reads the array at p in dir with Go, opened on its own or from
// the root's consolidated metadata.
func goReadAll(t *testing.T, dir, p string, consolidated bool) *zarr.NDArray {
	t.Helper()
	ctx := context.Background()
	store := zarr.NewLocalStoreReadOnly(dir)
	var a *zarr.Array
	var err error
	if consolidated {
		root, err := zarr.OpenGroup(ctx, store, "", nil)
		must(t, err)
		a, err = root.OpenArray(ctx, p)
		must(t, err)
	} else {
		a, err = zarr.OpenArray(ctx, store, p, nil)
		must(t, err)
	}
	n, err := a.ReadAll(ctx)
	must(t, err)
	return n
}

// TestConsolidatedHandles changes arrays and groups through handles opened
// from consolidated metadata (writes, appends, resizes and attributes),
// with both implementations, and compares every stored file byte for byte
// after each change. Then both read every array from both stores, opened
// on its own and from the consolidated metadata (which still describes the
// arrays as they were consolidated), and list the hierarchy from it.
func TestConsolidatedHandles(t *testing.T) {
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			o := pythonOracle(t)
			py, gd := t.TempDir(), t.TempDir()
			buildConsolidated(t, o, py, format)
			buildConsolidated(t, nil, gd, format)
			compareDirs(t, py, gd, "consolidated")
			for _, s := range handleSteps {
				pyErr, goErr := s.applyPython(t, o, py), s.applyGo(t, zarr.NewLocalStore(gd))
				if pyErr != nil || goErr != nil {
					t.Fatalf("%s: python %v; go %v", s, pyErr, goErr)
				}
				compareDirs(t, py, gd, "after "+s.String())
			}
			for _, a := range hierarchyArrays {
				for _, consolidated := range []bool{false, true} {
					var want wireArray
					must(t, o.call("read_all", map[string]any{"store": py, "path": a.path, "consolidated": consolidated}, &want))
					var other wireArray
					must(t, o.call("read_all", map[string]any{"store": gd, "path": a.path, "consolidated": consolidated}, &other))
					compareReads(t, fmt.Sprintf("%s (consolidated %v)", a.path, consolidated), want, map[string]*zarr.NDArray{
						"python reading go's store": mustFromWire(t, other),
						"go reading python's store": goReadAll(t, py, a.path, consolidated),
						"go reading its store":      goReadAll(t, gd, a.path, consolidated),
					})
				}
			}
			compareMembers(t, o, py, gd, true)
		})
	}
}

// mustFromWire decodes an int16 wire array (the test hierarchy's type).
func mustFromWire(t *testing.T, w wireArray) *zarr.NDArray {
	t.Helper()
	n, err := fromWire(w, zarr.MustDataType("int16"))
	must(t, err)
	return n
}

// compareReads requires every read to equal want, zarr-python's read of
// its own store.
func compareReads(t *testing.T, what string, want wireArray, got map[string]*zarr.NDArray) {
	t.Helper()
	w := mustFromWire(t, want)
	for name, g := range got {
		if err := sameArray(w, g); err != nil {
			t.Fatalf("%s: %s differs from python reading its store: %v", what, name, err)
		}
	}
}

// handleRecord is zarr-python's view of the hierarchy after the steps:
// every array read on its own and from the consolidated metadata, and the
// members listed from it.
type handleRecord struct {
	Reads             map[string]wireArray `json:"reads"`
	ConsolidatedReads map[string]wireArray `json:"consolidated_reads"`
	Listing           string               `json:"listing"`
}

// TestConsolidatedHandleFixtures replays the steps with Go and compares
// the result with zarr-python's recorded store and reads (or records them
// with -zarr.record).
func TestConsolidatedHandleFixtures(t *testing.T) {
	if *record {
		recordConsolidatedHandles(t, pythonOracle(t))
		return
	}
	b, err := os.ReadFile(filepath.Join(fixtureDir, "consolidated-handles.json"))
	if os.IsNotExist(err) {
		t.Skip("no recorded consolidated handles")
	}
	must(t, err)
	var records map[string]handleRecord
	must(t, json.Unmarshal(b, &records))
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			name := fmt.Sprintf("consolidated-handles-v%d", format)
			rec, ok := records[name]
			if !ok {
				t.Fatalf("%s is not recorded", name)
			}
			py, gd := unzipStore(t, name), t.TempDir()
			buildConsolidated(t, nil, gd, format)
			for _, s := range handleSteps {
				must(t, s.applyGo(t, zarr.NewLocalStore(gd)))
			}
			compareDirs(t, py, gd, "replay")
			for _, a := range hierarchyArrays {
				for _, c := range []struct {
					consolidated bool
					reads        map[string]wireArray
				}{{false, rec.Reads}, {true, rec.ConsolidatedReads}} {
					compareReads(t, fmt.Sprintf("%s (consolidated %v)", a.path, c.consolidated), c.reads[a.path], map[string]*zarr.NDArray{
						"go reading python's store": goReadAll(t, py, a.path, c.consolidated),
						"go reading its store":      goReadAll(t, gd, a.path, c.consolidated),
					})
				}
			}
			for _, dir := range []string{py, gd} {
				if got := goListing(t, dir, true); got != rec.Listing {
					t.Fatalf("listing:\npython: %s\ngo:     %s", rec.Listing, got)
				}
			}
		})
	}
}

// recordConsolidatedHandles records the steps with zarr-python.
func recordConsolidatedHandles(t *testing.T, o *oracle) {
	t.Helper()
	records := map[string]handleRecord{}
	for _, format := range []int{3, 2} {
		name := fmt.Sprintf("consolidated-handles-v%d", format)
		dir, err := filepath.Abs(filepath.Join(fixtureDir, name))
		must(t, err)
		must(t, os.RemoveAll(dir))
		buildConsolidated(t, o, dir, format)
		for _, s := range handleSteps {
			if err := s.applyPython(t, o, dir); err != nil {
				t.Fatalf("%s: %s: %v", name, s, err)
			}
		}
		rec := handleRecord{Reads: map[string]wireArray{}, ConsolidatedReads: map[string]wireArray{}, Listing: pyListing(t, o, dir, true)}
		for _, a := range hierarchyArrays {
			var direct, cons wireArray
			must(t, o.call("read_all", map[string]any{"store": dir, "path": a.path}, &direct))
			must(t, o.call("read_all", map[string]any{"store": dir, "path": a.path, "consolidated": true}, &cons))
			rec.Reads[a.path], rec.ConsolidatedReads[a.path] = direct, cons
		}
		records[name] = rec
		must(t, zipDir(dir))
	}
	b, err := json.MarshalIndent(records, "", "  ")
	must(t, err)
	must(t, os.WriteFile(filepath.Join(fixtureDir, "consolidated-handles.json"), append(b, '\n'), 0o644))
}

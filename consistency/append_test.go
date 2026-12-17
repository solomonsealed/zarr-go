package consistency

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// appendCase is an array and the appends made to it, in order.
type appendCase struct {
	name    string
	c       Case
	appends []appendOp
}

// appendOp appends n elements along axis, all of them the fill value if
// fill is set (so that no chunks are stored for them).
type appendOp struct {
	axis int
	n    uint64
	fill bool
}

func appendCases() []appendCase {
	none := compressors()
	return []appendCase{
		{"v3-int16", Case{ZarrFormat: 3, Shape: []uint64{5}, Chunks: []uint64{2}, DataType: raw(`"int16"`), Compressors: none},
			[]appendOp{{0, 4, false}, {0, 0, false}, {0, 3, true}}},
		{"v3-float32-2d", Case{ZarrFormat: 3, Shape: []uint64{3, 4}, Chunks: []uint64{2, 3}, DataType: raw(`"float32"`), FillValue: raw(`"NaN"`), Compressors: none},
			[]appendOp{{1, 3, false}, {0, 2, false}}},
		{"v3-sharded", Case{ZarrFormat: 3, Shape: []uint64{6}, Chunks: []uint64{2}, Shards: []uint64{4}, DataType: raw(`"int32"`), Compressors: none},
			[]appendOp{{0, 3, false}, {0, 5, false}}},
		{"v3-string", Case{ZarrFormat: 3, Shape: []uint64{3}, Chunks: []uint64{2}, DataType: raw(`"string"`)},
			[]appendOp{{0, 3, false}}},
		{"v3-zstd", Case{ZarrFormat: 3, Shape: []uint64{4, 2}, Chunks: []uint64{3, 2}, DataType: raw(`"uint16"`), Compressors: compressors(`{"name": "zstd", "configuration": {"level": 1, "checksum": false}}`)},
			[]appendOp{{0, 4, false}}},
		{"v2-f8-F", Case{ZarrFormat: 2, Shape: []uint64{2, 3}, Chunks: []uint64{2, 2}, DType: raw(`"<f8"`), Order: "F", Compressors: none},
			[]appendOp{{0, 1, false}, {1, 2, false}}},
		{"v2-i2", Case{ZarrFormat: 2, Shape: []uint64{4}, Chunks: []uint64{3}, DType: raw(`"<i2"`), Compressors: none},
			[]appendOp{{0, 5, false}, {0, 2, true}}},
	}
}

// appendStep is a step of an append case: a write of the whole array
// (Axis -1) or an append along Axis, which both implementations refuse if
// Refused is set.
type appendStep struct {
	Axis    int       `json:"axis"`
	Data    wireArray `json:"data"`
	Refused bool      `json:"refused,omitempty"`
	data    *zarr.NDArray
}

// appendSteps plans a case: a write of the whole array, its appends, two
// appends both must refuse (data of another rank, and for 2-d arrays, of
// another length along the axis not appended to), then one more append.
func appendSteps(t *testing.T, ac appendCase) []appendStep {
	t.Helper()
	spec, err := ac.c.goSpec()
	must(t, err)
	// A scratch Go array gives the data type and the fill value.
	scratch, err := zarr.CreateArray(context.Background(), zarr.NewMemoryStore(), "arr", spec, nil)
	must(t, err)
	dt, fill, shape := scratch.DataType(), scratch.FillValue(), scratch.Shape()
	rng := rand.New(rand.NewSource(seedOf(ac.name)))
	step := func(axis int, dataShape []uint64, pFill float64, refused bool) appendStep {
		d := genDataSafe(rng, dt, dataShape, fill, pFill, ac.c.Safe)
		return appendStep{Axis: axis, Data: toWire(d), Refused: refused, data: d}
	}
	steps := []appendStep{step(-1, shape, 0.1, false)}
	grow := func(op appendOp) {
		ds := slices.Clone(shape)
		ds[op.axis] = op.n
		pFill := 0.1
		if op.fill {
			pFill = 1
		}
		steps = append(steps, step(op.axis, ds, pFill, false))
		shape[op.axis] += op.n
	}
	for _, op := range ac.appends {
		grow(op)
	}
	steps = append(steps, step(0, append(slices.Clone(shape), 1), 0.1, true))
	if len(shape) > 1 {
		ds := slices.Clone(shape)
		ds[0], ds[1] = 1, ds[1]+1
		steps = append(steps, step(0, ds, 0.1, true))
	}
	grow(appendOp{axis: 0, n: 2})
	return steps
}

// TestAppend appends to arrays with both implementations, along each axis
// and through shards, edge chunks, fill values and compressors, and
// compares the stores and reads after each append. Appends both must
// refuse leave both stores as they were, and the Go array, opened again,
// keeps its shape and appends from there.
func TestAppend(t *testing.T) {
	for _, ac := range appendCases() {
		t.Run(ac.name, func(t *testing.T) {
			o := pythonOracle(t)
			h := newHarness(t, o, ac.c, seedOf(t.Name()))
			if !h.create() {
				t.Fatal("both refused the case")
			}
			for _, s := range appendSteps(t, ac) {
				switch {
				case s.Axis < 0:
					h.write(selection{Kind: "orthogonal"}, s.data)
					h.crossRead("after full write")
				case s.Refused:
					h.refusedAppend(s.Axis, s.data)
				default:
					h.appendData(s.Axis, s.data)
				}
			}
		})
	}
}

// appendData appends with both implementations.
func (h *harness) appendData(axis int, data *zarr.NDArray) {
	t := h.t
	t.Helper()
	h.report.Ops++
	pyErr := h.o.call("append", h.pyReq(map[string]any{"data": toWire(data), "axis": axis}), nil)
	goErr := h.goArr.Append(h.ctx, data, axis)
	if pyErr != nil || goErr != nil {
		t.Fatalf("append %v along axis %d: python %v; go %v", data.Shape, axis, pyErr, goErr)
	}
	when := fmt.Sprintf("after appending %v along axis %d", data.Shape, axis)
	h.compareStores(when)
	h.crossRead(when)
}

// refusedAppend requires both implementations to refuse an append and to
// leave their stores byte for byte as they were. The Go array is then
// opened again, with the shape it had.
func (h *harness) refusedAppend(axis int, data *zarr.NDArray) {
	t := h.t
	t.Helper()
	h.report.Ops++
	py, gs, shape := files(t, h.pyDir), files(t, h.goDir), h.goArr.Shape()
	pyErr := h.o.call("append", h.pyReq(map[string]any{"data": toWire(data), "axis": axis}), nil)
	goErr := h.goArr.Append(h.ctx, data, axis)
	if pyErr == nil || goErr == nil {
		t.Fatalf("append %v along axis %d to %v: python %v; go %v (both must refuse)", data.Shape, axis, shape, pyErr, goErr)
	}
	h.report.Errors++
	if !maps.EqualFunc(py, files(t, h.pyDir), bytes.Equal) {
		t.Fatalf("a refused append of %v changed python's store", data.Shape)
	}
	if !maps.EqualFunc(gs, files(t, h.goDir), bytes.Equal) {
		t.Fatalf("a refused append of %v changed go's store", data.Shape)
	}
	a, err := zarr.OpenArray(h.ctx, zarr.NewLocalStore(h.goDir), "arr", nil)
	must(t, err)
	if !slices.Equal(h.goArr.Shape(), shape) || !slices.Equal(a.Shape(), shape) {
		t.Fatalf("after a refused append: shape %v, reopened %v, want %v", h.goArr.Shape(), a.Shape(), shape)
	}
	h.goArr = a
	h.crossRead("after a refused append")
}

// appendFixture is a recorded append case: its steps, zarr-python's
// store after them and zarr-python's read of the array.
type appendFixture struct {
	Name  string       `json:"name"`
	Case  Case         `json:"case"`
	Steps []appendStep `json:"steps"`
	All   wireArray    `json:"all"`
}

// TestAppendFixtures replays the recorded append cases with Go (or
// records them with -zarr.record).
func TestAppendFixtures(t *testing.T) {
	if *record {
		recordAppends(t, pythonOracle(t))
		return
	}
	b, err := os.ReadFile(filepath.Join(fixtureDir, "append.json"))
	if os.IsNotExist(err) {
		t.Skip("no recorded appends")
	}
	must(t, err)
	var fxs []appendFixture
	must(t, json.Unmarshal(b, &fxs))
	for _, fx := range fxs {
		t.Run(fx.Name, func(t *testing.T) {
			ctx := context.Background()
			pyDir, goDir := unzipStore(t, "append-"+fx.Name), t.TempDir()
			spec, err := fx.Case.goSpec()
			must(t, err)
			ga, err := zarr.CreateArray(ctx, zarr.NewLocalStore(goDir), "arr", spec, nil)
			must(t, err)
			dt := ga.DataType()
			for _, s := range fx.Steps {
				data, err := fromWire(s.Data, dt)
				must(t, err)
				switch {
				case s.Axis < 0:
					must(t, ga.Set(ctx, data))
				case s.Refused:
					before, shape := files(t, goDir), ga.Shape()
					if err := ga.Append(ctx, data, s.Axis); err == nil {
						t.Fatalf("append %v: zarr-python refused it, go did not", data.Shape)
					}
					if !maps.EqualFunc(before, files(t, goDir), bytes.Equal) {
						t.Fatalf("a refused append of %v changed the store", data.Shape)
					}
					ga, err = zarr.OpenArray(ctx, zarr.NewLocalStore(goDir), "arr", nil)
					must(t, err)
					if !slices.Equal(ga.Shape(), shape) {
						t.Fatalf("reopened after a refused append: shape %v, want %v", ga.Shape(), shape)
					}
				default:
					must(t, ga.Append(ctx, data, s.Axis))
				}
			}
			h := &harness{t: t, c: fx.Case, ctx: ctx, pyDir: pyDir, goDir: goDir, goArr: ga, dt: dt, report: &caseReport{}}
			h.compareStores("replay")
			want, err := fromWire(fx.All, dt)
			must(t, err)
			pa, err := zarr.OpenArray(ctx, zarr.NewLocalStoreReadOnly(pyDir), "arr", nil)
			must(t, err)
			for _, a := range []struct {
				name string
				arr  *zarr.Array
			}{{"zarr-python's array", pa}, {"its array", ga}} {
				got, err := a.arr.ReadAll(ctx)
				must(t, err)
				if err := sameArray(want, got); err != nil {
					t.Fatalf("go reading %s: %v", a.name, err)
				}
			}
		})
	}
}

// recordAppends records the append cases with zarr-python.
func recordAppends(t *testing.T, o *oracle) {
	t.Helper()
	var fxs []appendFixture
	for _, ac := range appendCases() {
		dir, err := filepath.Abs(filepath.Join(fixtureDir, "append-"+ac.name))
		must(t, err)
		must(t, os.RemoveAll(dir))
		must(t, o.call("create", map[string]any{"store": dir, "path": "arr", "case": ac.c}, nil))
		fx := appendFixture{Name: ac.name, Case: ac.c}
		for _, s := range appendSteps(t, ac) {
			req := map[string]any{"store": dir, "path": "arr", "data": s.Data}
			var err error
			if s.Axis < 0 {
				req["selection"] = selection{Kind: "orthogonal"}
				err = o.call("write", req, nil)
			} else {
				req["axis"] = s.Axis
				err = o.call("append", req, nil)
			}
			if (err != nil) != s.Refused {
				t.Fatalf("%s: append %v along axis %d: %v (refusal expected: %v)", ac.name, s.Data.Shape, s.Axis, err, s.Refused)
			}
			fx.Steps = append(fx.Steps, s)
		}
		must(t, o.call("read_all", map[string]any{"store": dir, "path": "arr"}, &fx.All))
		must(t, zipDir(dir))
		fxs = append(fxs, fx)
	}
	b, err := json.MarshalIndent(fxs, "", "  ")
	must(t, err)
	must(t, os.WriteFile(filepath.Join(fixtureDir, "append.json"), append(b, '\n'), 0o644))
}

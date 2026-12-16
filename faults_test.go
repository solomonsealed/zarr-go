package zarr

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
)

// Every operation is run once for each store call it makes, with that
// call failing (TestStoreFaults), to check that store errors reach the
// caller, that no failure passes for success, and that running the
// operation again after a failure gives what it gives without one.

// errInjected is the error a faultStore fails with.
var errInjected = errors.New("injected store failure")

type faultMode int

const (
	failCall     faultMode = iota // the call fails with errInjected
	cancelCall                    // the context is canceled: this and later calls fail with it
	cancelUnseen                  // the context is canceled, but the store ignores it
)

func (m faultMode) String() string {
	return [...]string{"fail", "cancel", "cancel-unseen"}[m]
}

// faultStore is a MemoryStore whose at-th call (counting from 1) faults.
type faultStore struct {
	*MemoryStore
	mode   faultMode
	at     int
	cancel context.CancelFunc

	mu    sync.Mutex
	calls int
	fired bool
}

func (s *faultStore) enter(ctx context.Context) error {
	s.mu.Lock()
	s.calls++
	hit := s.calls == s.at
	s.fired = s.fired || hit
	s.mu.Unlock()
	if hit {
		if s.mode == failCall {
			return fmt.Errorf("call %d: %w", s.at, errInjected)
		}
		s.cancel()
	}
	if s.mode == cancelCall {
		return ctx.Err()
	}
	return nil
}

// A failing Get says the key exists on even calls, so that callers
// checking ok before err are caught too.
func (s *faultStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	if err := s.enter(ctx); err != nil {
		return nil, s.at%2 == 0, err
	}
	return s.MemoryStore.Get(ctx, key, r)
}

func (s *faultStore) Set(ctx context.Context, key string, value []byte) error {
	if err := s.enter(ctx); err != nil {
		return err
	}
	return s.MemoryStore.Set(ctx, key, value)
}

func (s *faultStore) Delete(ctx context.Context, key string) error {
	if err := s.enter(ctx); err != nil {
		return err
	}
	return s.MemoryStore.Delete(ctx, key)
}

func (s *faultStore) List(ctx context.Context, prefix string) ([]string, error) {
	if err := s.enter(ctx); err != nil {
		return nil, err
	}
	return s.MemoryStore.List(ctx, prefix)
}

func (s *faultStore) ListDir(ctx context.Context, prefix string) ([]string, error) {
	if err := s.enter(ctx); err != nil {
		return nil, err
	}
	return s.MemoryStore.ListDir(ctx, prefix)
}

func (s *faultStore) snapshot() map[string]string {
	s.MemoryStore.mu.RLock()
	defer s.MemoryStore.mu.RUnlock()
	out := map[string]string{}
	for k, v := range s.MemoryStore.data {
		out[k] = string(v)
	}
	return out
}

// faultTree is the hierarchy the operations work on: a Zarr v3 group g
// with a chunked and a sharded array (half its shards absent), a
// consolidated Zarr v2 group, to which an array whose metadata needs a
// repair (stored before its first write) was added later, and at huge a
// 2^32 × 2^32 uint8 array of unit chunks holding 7 at (0, 0) and 8 at
// (5, 7). The groups do not mix formats: a Zarr v3 group consolidates
// only Zarr v3 members.
func faultTree(t *testing.T) map[string]string {
	t.Helper()
	ctx := context.Background()
	s := NewMemoryStore()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	_, err := CreateGroup(ctx, s, "g/h", GroupSpec{Attributes: map[string]any{"k": "v"}}, nil)
	check(err)
	a, err := CreateArray(ctx, s, "g/a", ArraySpec{Shape: []uint64{6, 4}, ChunkShape: []uint64{2, 2}, DataType: "int32",
		Attributes: map[string]any{"units": "m"}}, nil)
	check(err)
	check(a.Set(ctx, seqInt32(6, 4)))
	sh, err := CreateArray(ctx, s, "g/s", ArraySpec{Shape: []uint64{8, 8}, ChunkShape: []uint64{2, 2}, ShardShape: []uint64{4, 4},
		DataType: "int32"}, nil)
	check(err)
	check(sh.Set(ctx, seqInt32(4, 8), Slice(0, 4)))
	_, err = CreateGroup(ctx, s, "v2/c", GroupSpec{ZarrFormat: 2, Attributes: map[string]any{"n": 2}}, nil)
	check(err)
	b, err := CreateArray(ctx, s, "v2/b", ArraySpec{ZarrFormat: 2, Shape: []uint64{5}, ChunkShape: []uint64{2}, DataType: "<i4",
		Attributes: map[string]any{"x": 1}}, nil)
	check(err)
	check(b.Set(ctx, seqInt32(5)))
	_, err = ConsolidateMetadata(ctx, s, "v2")
	check(err)
	check(s.Set(ctx, "v2/r/.zarray", []byte(v2ArrayDoc(`[6]`, `[0]`))))
	huge, err := CreateArray(ctx, s, "huge", ArraySpec{Shape: []uint64{1 << 32, 1 << 32}, ChunkShape: []uint64{1, 1}, DataType: "uint8"}, nil)
	check(err)
	for _, v := range []struct {
		i, j int64
		x    uint8
	}{{0, 0, 7}, {5, 7, 8}} {
		x, _ := FromSlice([]uint64{}, []uint8{v.x})
		check(huge.Set(ctx, x, Index(v.i), Index(v.j)))
	}
	return (&faultStore{MemoryStore: s}).snapshot()
}

// seqInt32 is an int32 array of the given shape holding 1, 2, 3, ...
func seqInt32(shape ...uint64) *NDArray {
	vals := make([]int32, numElements(shape))
	for i := range vals {
		vals[i] = int32(i + 1)
	}
	n, _ := FromSlice(shape, vals)
	return n
}

func int32s(shape []uint64, vals ...int32) *NDArray {
	n, _ := FromSlice(shape, vals)
	return n
}

// describe renders what an operation returned, for comparison.
func describe(v any) string {
	switch v := v.(type) {
	case *NDArray:
		return fmt.Sprintf("%v %x", v.Shape, v.Data)
	case *Array:
		return fmt.Sprintf("array %q %v %s %v", v.Path(), v.Shape(), v.DataType().Name, v.Attributes())
	case *Group:
		return fmt.Sprintf("group %q %v", v.Path(), v.Attributes())
	case []Node:
		var parts []string
		for _, n := range v {
			parts = append(parts, describe(n))
		}
		return strings.Join(parts, "; ")
	}
	return fmt.Sprint(v)
}

// faultCase is an operation: open (optional) gets the node it works on,
// op does the work. When an operation fails after open succeeded, it is
// retried on the same node, so a failure must leave the node usable.
type faultCase struct {
	name string
	open func(ctx context.Context, s *faultStore, o *Options) (any, error)
	op   func(ctx context.Context, s *faultStore, o *Options, n any) (any, error)
	// once marks operations that cannot be repeated with the same effect.
	once bool
}

func openArrayAt(p string) func(context.Context, *faultStore, *Options) (any, error) {
	return func(ctx context.Context, s *faultStore, o *Options) (any, error) { return OpenArray(ctx, s, p, o) }
}

func openGroupAt(p string) func(context.Context, *faultStore, *Options) (any, error) {
	return func(ctx context.Context, s *faultStore, o *Options) (any, error) { return OpenGroup(ctx, s, p, o) }
}

// onArray adapts an operation on an array that returns only an error.
func onArray(f func(ctx context.Context, a *Array) error) func(context.Context, *faultStore, *Options, any) (any, error) {
	return func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) {
		return nil, f(ctx, n.(*Array))
	}
}

func readArray(f func(ctx context.Context, a *Array) (*NDArray, error)) func(context.Context, *faultStore, *Options, any) (any, error) {
	return func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) { return f(ctx, n.(*Array)) }
}

func create(o *Options, overwrite bool) *CreateOptions {
	return &CreateOptions{Options: *o, Overwrite: overwrite}
}

var faultCases = []faultCase{
	{name: "Open", op: func(ctx context.Context, s *faultStore, o *Options, _ any) (any, error) {
		return Open(ctx, s, "g/a", o)
	}},
	{name: "OpenGroup/consolidated", op: func(ctx context.Context, s *faultStore, o *Options, _ any) (any, error) {
		g, err := OpenGroup(ctx, s, "v2", o)
		if err != nil {
			return nil, err
		}
		return g.Members(ctx)
	}},
	{name: "Members", open: openGroupAt("g"), op: func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) {
		return n.(*Group).Members(ctx)
	}},
	{name: "Walk", open: openGroupAt("g"), op: func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) {
		var seen []string
		err := n.(*Group).Walk(ctx, func(rel string, n Node) error {
			seen = append(seen, rel+": "+describe(n))
			return nil
		})
		return seen, err
	}},
	{name: "ReadAll", open: openArrayAt("g/a"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.ReadAll(ctx)
	})},
	{name: "Get", open: openArrayAt("g/a"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.Get(ctx, Slice(1, 5), Slice(1, 3))
	})},
	{name: "ReadChunk", open: openArrayAt("g/a"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.ReadChunk(ctx, []uint64{1, 1})
	})},
	{name: "ReadAll/sharded", open: openArrayAt("g/s"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.ReadAll(ctx)
	})},
	{name: "Get/sharded", open: openArrayAt("g/s"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.Get(ctx, Slice(1, 3), Slice(1, 7))
	})},
	{name: "GetCoordinates/sharded", open: openArrayAt("g/s"), op: readArray(func(ctx context.Context, a *Array) (*NDArray, error) {
		return a.GetCoordinates(ctx, []int64{0, 3, 7, 1}, []int64{1, 6, 7, 1})
	})},
	{name: "Set", open: openArrayAt("g/a"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Set(ctx, int32s([]uint64{}, -1))
	})},
	{name: "Set/partial", open: openArrayAt("g/a"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Set(ctx, int32s([]uint64{}, 99), Slice(1, 5), Slice(1, 3))
	})},
	{name: "Set/fill", open: openArrayAt("g/a"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Set(ctx, int32s([]uint64{}, 0), Slice(0, 4), Slice(0, 2))
	})},
	{name: "Set/sharded", open: openArrayAt("g/s"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Set(ctx, int32s([]uint64{}, 5), Slice(3, 6), Slice(1, 6))
	})},
	{name: "SetCoordinates", open: openArrayAt("g/s"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.SetCoordinates(ctx, int32s([]uint64{3}, 7, 8, 9), []int64{0, 5, 7}, []int64{0, 5, 2})
	})},
	{name: "Set/repair", open: openArrayAt("v2/r"), op: onArray(func(ctx context.Context, a *Array) error {
		one, _ := FromSlice([]uint64{}, []int16{3})
		return a.Set(ctx, one, Index(1))
	})},
	{name: "Resize", open: openArrayAt("g/a"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Resize(ctx, []uint64{3, 2})
	})},
	{name: "Resize/sharded", open: openArrayAt("g/s"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Resize(ctx, []uint64{2, 9})
	})},
	// More chunk positions than Resize visits one by one: the stored
	// chunks outside are found by listing.
	{name: "Resize/huge sparse", open: openArrayAt("huge"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.Resize(ctx, []uint64{3, 1 << 32})
	})},
	{name: "Append", open: openArrayAt("g/a"), once: true, op: onArray(func(ctx context.Context, a *Array) error {
		return a.Append(ctx, seqInt32(6, 1), 1)
	})},
	{name: "Array.SetAttributes", open: openArrayAt("v2/b"), op: onArray(func(ctx context.Context, a *Array) error {
		return a.SetAttributes(ctx, map[string]any{"y": 2})
	})},
	{name: "Group.SetAttributes", open: openGroupAt("g"), op: func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) {
		return nil, n.(*Group).SetAttributes(ctx, map[string]any{"z": 3})
	}},
	{name: "Group.SetAttributes/v2", open: openGroupAt("v2/c"), op: func(ctx context.Context, _ *faultStore, _ *Options, n any) (any, error) {
		return nil, n.(*Group).SetAttributes(ctx, map[string]any{"z": 3})
	}},
	{name: "CreateArray", op: func(ctx context.Context, s *faultStore, o *Options, _ any) (any, error) {
		return CreateArray(ctx, s, "x/y/z", ArraySpec{Shape: []uint64{3}, DataType: "uint8", Attributes: map[string]any{"a": 1}}, create(o, false))
	}},
	{name: "CreateArray/v2", op: func(ctx context.Context, s *faultStore, o *Options, _ any) (any, error) {
		return CreateArray(ctx, s, "x/y", ArraySpec{ZarrFormat: 2, Shape: []uint64{3}, DataType: "|u1", Attributes: map[string]any{"a": 1}}, create(o, false))
	}},
	{name: "CreateGroup/overwrite", op: func(ctx context.Context, s *faultStore, o *Options, _ any) (any, error) {
		return CreateGroup(ctx, s, "g", GroupSpec{Attributes: map[string]any{"new": true}}, create(o, true))
	}},
	{name: "Group.CreateArray", open: openGroupAt("g/h"), op: func(ctx context.Context, _ *faultStore, o *Options, n any) (any, error) {
		return n.(*Group).CreateArray(ctx, "x", ArraySpec{Shape: []uint64{2}, DataType: "int8"}, create(o, false))
	}},
	{name: "ConsolidateMetadata", op: func(ctx context.Context, s *faultStore, _ *Options, _ any) (any, error) {
		g, err := ConsolidateMetadata(ctx, s, "g")
		if err != nil {
			return nil, err
		}
		return g.Members(ctx)
	}},
	{name: "ConsolidateMetadata/v2", op: func(ctx context.Context, s *faultStore, _ *Options, _ any) (any, error) {
		return ConsolidateMetadata(ctx, s, "v2")
	}},
}

type faultRun struct {
	node   any
	opened bool
	out    string
	err    error
}

func (c faultCase) run(ctx context.Context, s *faultStore, o *Options, prev *faultRun) faultRun {
	var r faultRun
	if prev != nil && prev.opened {
		r.node, r.opened = prev.node, true
	} else if c.open != nil {
		if r.node, r.err = c.open(ctx, s, o); r.err != nil {
			return r
		}
		r.opened = true
	}
	var out any
	out, r.err = c.op(ctx, s, o, r.node)
	if r.err == nil {
		r.out = describe(out)
	}
	return r
}

func TestStoreFaults(t *testing.T) {
	tree := faultTree(t)
	for _, c := range faultCases {
		for _, conc := range []int{1, 4} {
			t.Run(fmt.Sprintf("%s/concurrency=%d", c.name, conc), func(t *testing.T) {
				o := &Options{Concurrency: conc}
				s := &faultStore{MemoryStore: &MemoryStore{data: map[string][]byte{}}}
				for k, v := range tree {
					s.data[k] = []byte(v)
				}
				clean := c.run(context.Background(), s, o, nil)
				if clean.err != nil {
					t.Fatal(clean.err)
				}
				want := s.snapshot()
				for _, mode := range []faultMode{failCall, cancelCall, cancelUnseen} {
					for at := 1; at <= s.calls; at++ {
						checkFault(t, c, mode, at, o, tree, clean.out, want)
					}
				}
			})
		}
	}
}

// checkFault runs c with its at-th store call faulting, then again
// without faults.
func checkFault(t *testing.T, c faultCase, mode faultMode, at int, o *Options, tree map[string]string, out string, want map[string]string) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &faultStore{MemoryStore: &MemoryStore{data: map[string][]byte{}}, mode: mode, at: at, cancel: cancel}
	for k, v := range tree {
		s.data[k] = []byte(v)
	}
	r := c.run(ctx, s, o, nil)
	where := fmt.Sprintf("%v at call %d", mode, at)
	switch {
	case !s.fired:
		t.Errorf("%s: only %d calls", where, s.calls)
		return
	case mode == failCall && !errors.Is(r.err, errInjected):
		t.Errorf("%s: got error %v", where, r.err)
		return
	case mode == cancelCall && !errors.Is(r.err, context.Canceled):
		t.Errorf("%s: got error %v", where, r.err)
		return
	case mode == cancelUnseen && r.err != nil && !errors.Is(r.err, context.Canceled):
		t.Errorf("%s: got error %v", where, r.err)
		return
	case r.err == nil:
		// The store missed the cancellation, and the operation finished.
		if r.out != out || !maps.Equal(s.snapshot(), want) {
			t.Errorf("%s: succeeded with a different result:\n%s\nwant\n%s\nstore %v", where, r.out, out, diffKeys(s.snapshot(), want))
		}
		return
	}
	if c.once {
		return
	}
	s.at = 0
	again := c.run(context.Background(), s, o, &r)
	if errors.Is(again.err, ErrExists) && maps.Equal(s.snapshot(), want) {
		return // a creation stored everything but failed after
	}
	if again.err != nil {
		t.Errorf("%s (%v): running again: %v", where, r.err, again.err)
	} else if again.out != out || !maps.Equal(s.snapshot(), want) {
		t.Errorf("%s (%v): running again gave\n%s\nwant\n%s\nstore %v", where, r.err, again.out, out, diffKeys(s.snapshot(), want))
	}
}

// diffKeys lists the keys whose values differ.
func diffKeys(got, want map[string]string) []string {
	var out []string
	for k, v := range got {
		if w, ok := want[k]; !ok {
			out = append(out, "+"+k)
		} else if v != w {
			out = append(out, "~"+k)
		}
	}
	for k := range want {
		if _, ok := got[k]; !ok {
			out = append(out, "-"+k)
		}
	}
	slices.Sort(out)
	return out
}

// Reads and writes with a context that is done fail, even on a store that
// does not look at it: they used to skip chunks and return the fill value,
// or leave a resize half done, without an error.
func TestCanceledContext(t *testing.T) {
	ctx := context.Background()
	s := NewMemoryStore()
	a, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{1}, DataType: "int32"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Set(ctx, seqInt32(4)); err != nil {
		t.Fatal(err)
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	for name, op := range map[string]func() error{
		"ReadAll":   func() error { _, err := a.ReadAll(done); return err },
		"ReadChunk": func() error { _, err := a.ReadChunk(done, []uint64{0}); return err },
		"Set":       func() error { return a.Set(done, seqInt32(4)) },
		"Resize":    func() error { return a.Resize(done, []uint64{1}) },
	} {
		for range 20 { // the pool used to admit some tasks, at random
			if err := op(); !errors.Is(err, context.Canceled) {
				t.Errorf("%s: %v", name, err)
				break
			}
		}
	}
	if !slices.Equal(a.Shape(), []uint64{4}) {
		t.Errorf("shape %v", a.Shape())
	}
}

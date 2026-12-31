package zarr

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// remoteStore is a MemoryStore whose calls take time. In a synctest bubble the
// clock moves only when every goroutine waits, so what these tests count does
// not depend on the machine.
type remoteStore struct {
	*MemoryStore
	wait func(key string) time.Duration
	fail []string // the keys whose calls fail

	mu        sync.Mutex
	keys      []string // of the calls, in the order in which they start
	now, most int      // calls in progress
}

func (s *remoteStore) call(key string) error {
	s.mu.Lock()
	s.keys = append(s.keys, key)
	s.now++
	s.most = max(s.most, s.now)
	s.mu.Unlock()
	time.Sleep(s.wait(key))
	s.mu.Lock()
	defer s.mu.Unlock()
	s.now--
	if slices.Contains(s.fail, key) {
		return fmt.Errorf("%s: %w", key, errInjected)
	}
	return nil
}

func (s *remoteStore) Get(ctx context.Context, key string, r ByteRange) ([]byte, bool, error) {
	if err := s.call(key); err != nil {
		return nil, false, err
	}
	return s.MemoryStore.Get(ctx, key, r)
}

func (s *remoteStore) Set(ctx context.Context, key string, value []byte) error {
	if err := s.call(key); err != nil {
		return err
	}
	return s.MemoryStore.Set(ctx, key, value)
}

func (s *remoteStore) SetIfNotExists(ctx context.Context, key string, value []byte) error {
	if err := s.call(key); err != nil {
		return err
	}
	return s.MemoryStore.SetIfNotExists(ctx, key, value)
}

func (s *remoteStore) Delete(ctx context.Context, key string) error {
	if err := s.call(key); err != nil {
		return err
	}
	return s.MemoryStore.Delete(ctx, key)
}

func (s *remoteStore) List(ctx context.Context, prefix string) ([]string, error) {
	if err := s.call(prefix + "*"); err != nil {
		return nil, err
	}
	return s.MemoryStore.List(ctx, prefix)
}

func (s *remoteStore) ListDir(ctx context.Context, prefix string) ([]string, error) {
	if err := s.call(prefix + "*"); err != nil {
		return nil, err
	}
	return s.MemoryStore.ListDir(ctx, prefix)
}

// uncompressed describes an array without a compressor: the encoder that all
// arrays share must not be made in a synctest bubble.
func uncompressed(format int, chunks uint64) ArraySpec {
	return ArraySpec{ZarrFormat: format, Shape: []uint64{chunks}, ChunkShape: []uint64{1}, DataType: map[int]string{3: "uint8", 2: "|u1"}[format],
		Compressors: []CodecSpec{}, Attributes: map[string]any{"units": "m"}}
}

// nodeTree returns the keys and values of a hierarchy with arrays at the given
// paths, and at "full" one of the given number of chunks, which hold 7.
func nodeTree(t *testing.T, format int, chunks uint64, arrays ...string) map[string]string {
	ctx := context.Background()
	s := NewMemoryStore()
	for _, p := range arrays {
		_, err := CreateArray(ctx, s, p, uncompressed(format, 1), nil)
		must(t, err)
	}
	full, err := CreateArray(ctx, s, "full", uncompressed(format, chunks), nil)
	must(t, err)
	seven, _ := FromSlice([]uint64{}, []uint8{7})
	must(t, full.Set(ctx, seven))
	return (&faultStore{MemoryStore: s}).snapshot()
}

// nodeOp is an operation on nodes that returns what describe renders.
type nodeOp func(ctx context.Context, s *remoteStore, format int, o Options) (any, error)

func openAt(p string) nodeOp {
	return func(ctx context.Context, s *remoteStore, _ int, o Options) (any, error) { return Open(ctx, s, p, &o) }
}

func membersOf(p string) nodeOp {
	return func(ctx context.Context, s *remoteStore, _ int, o Options) (any, error) {
		g, err := OpenGroup(ctx, s, p, &o)
		if err != nil {
			return nil, err
		}
		return g.Members(ctx)
	}
}

func consolidate(p string) nodeOp {
	return func(ctx context.Context, s *remoteStore, _ int, _ Options) (any, error) {
		g, err := ConsolidateMetadata(ctx, s, p)
		if err != nil {
			return nil, err
		}
		v, _, _ := s.MemoryStore.Get(ctx, joinKey(p, map[int]string{3: "zarr.json", 2: ".zmetadata"}[g.ZarrFormat()]), ByteRange{})
		return string(v), nil
	}
}

func createAt(p string, overwrite bool) nodeOp {
	return func(ctx context.Context, s *remoteStore, format int, o Options) (any, error) {
		return CreateArray(ctx, s, p, uncompressed(format, 1), &CreateOptions{Options: o, Overwrite: overwrite})
	}
}

// Opening, listing, consolidating, creating and overwriting nodes have up to
// Concurrency store calls in progress. They used to make one after another,
// each a round trip to a remote store.
func TestNodeRoundTrips(t *testing.T) {
	var arrays []string
	for i := range 100 {
		arrays = append(arrays, fmt.Sprintf("wide/a%02d", i), fmt.Sprintf("deep/g%02d/a%d", i/5, i%5))
	}
	type count struct{ calls, trips int }
	for _, format := range []int{3, 2} {
		tree := nodeTree(t, format, 100, arrays...)
		for _, tc := range []struct {
			name        string
			concurrency int
			run         nodeOp
			v3, v2      count // at most
		}{
			{"open an array", 0, openAt("full"), count{1, 1}, count{3, 2}},
			{"list 100 arrays", 0, membersOf("wide"), count{102, 9}, count{206, 19}},
			{"list 100 arrays", 4, membersOf("wide"), count{102, 27}, count{206, 55}},
			{"list 100 arrays", 1, membersOf("wide"), count{102, 102}, count{206, 206}},
			{"list 5 arrays", 0, membersOf("deep/g00"), count{7, 3}, count{16, 6}},
			{"consolidate 100 arrays", 0, consolidate("wide"), count{104, 11}, count{213, 25}},
			{"consolidate 100 arrays in 20 groups", 0, consolidate("deep"), count{144, 15}, count{293, 33}},
			{"create an array two groups down", 0, createAt("deep/g00/new", false), count{14, 3}, count{17, 5}},
			{"overwrite an array of 100 chunks", 0, createAt("full", true), count{111, 13}, count{114, 15}},
			{"overwrite an array of 100 chunks", 4, createAt("full", true), count{111, 31}, count{114, 33}},
		} {
			t.Run(fmt.Sprintf("v%d/%s/%d", format, tc.name, tc.concurrency), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					s := &remoteStore{MemoryStore: storeOf(tree), wait: func(string) time.Duration { return time.Second }}
					start := time.Now()
					_, err := tc.run(t.Context(), s, format, Options{Concurrency: tc.concurrency})
					must(t, err)
					got, want := count{len(s.keys), int(time.Since(start) / time.Second)}, tc.v3
					if format == 2 {
						want = tc.v2
					}
					t.Logf("%d calls, %d at once, %d round trips", got.calls, s.most, got.trips)
					if got.calls > want.calls || got.trips > want.trips {
						t.Errorf("%+v, want at most %+v", got, want)
					}
					limit := tc.concurrency
					if limit == 0 {
						limit = 16
					}
					if s.most > limit {
						t.Errorf("%d calls at once, want at most %d", s.most, limit)
					}
				})
			})
		}
	}
}

// What an operation on nodes returns does not depend on the order in which
// the store answers. Of several calls that fail, the error is that of the
// first in the order in which one after another would be made. No call is in
// progress when the operation returns, and an overwrite that failed leaves the
// whole old array or none.
func TestNodeCallsInOrder(t *testing.T) {
	for _, format := range []int{3, 2} {
		tree := nodeTree(t, format, 6, "g/a", "g/b", "g/c/x", "g/c/y", "g/d/x")
		for name, run := range map[string]nodeOp{
			"Open": openAt("g"), "Members": membersOf("g"), "ConsolidateMetadata": consolidate("g"),
			"CreateArray": createAt("g/c/new/z", false), "CreateArray/exists": createAt("g/c/x", false),
			"CreateArray/in an array": createAt("g/a/b/x", false), "CreateArray/overwrite": createAt("full", true),
		} {
			t.Run(fmt.Sprintf("v%d/%s", format, name), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					try := func(concurrency, seed int, fail ...string) (*remoteStore, string) {
						s := &remoteStore{MemoryStore: storeOf(tree), fail: fail, wait: func(key string) time.Duration {
							h := fnv.New32a()
							fmt.Fprint(h, seed, key)
							return time.Duration(h.Sum32()%1000) * time.Millisecond
						}}
						out, err := run(t.Context(), s, format, Options{Concurrency: concurrency})
						if s.now > 0 {
							t.Errorf("%d calls in progress after it returned", s.now)
						}
						if err != nil {
							return s, err.Error()
						}
						return s, describe(out)
					}
					one, _ := try(1, 0)
					slices.Sort(one.keys)
					// Every two calls fail, every one alone, and none.
					keys := append(slices.Compact(one.keys), "none")
					for i, a := range keys {
						for _, b := range keys[i:] {
							_, want := try(1, 0, a, b)
							for seed := range 2 {
								s, got := try(16, seed, a, b)
								if got != want {
									t.Errorf("failing %s, %s: got %s\nwant %s", a, b, got, want)
								}
								if name == "CreateArray/overwrite" {
									checkOverwritten(t, s, tree, a != "none")
								}
							}
						}
					}
				})
			})
		}
	}
}

// checkOverwritten checks what overwriting the array full of tree has left.
func checkOverwritten(t *testing.T, s *remoteStore, tree map[string]string, failed bool) {
	t.Helper()
	for k, v := range tree {
		if !strings.HasPrefix(k, "full/") && string(s.data[k]) != v {
			t.Errorf("failing %q: %s, outside the array, holds %q, before %q", s.fail, k, s.data[k], v)
		}
	}
	a, err := OpenArray(t.Context(), s.MemoryStore, "full", nil)
	if failed && errors.Is(err, ErrNotFound) || !failed && err == nil {
		return
	}
	must(t, err)
	vals, err := a.ReadAll(t.Context())
	must(t, err)
	if a.Attributes()["units"] != "m" || len(vals.Data) != 6 || slices.ContainsFunc(vals.Data, func(v byte) bool { return v != 7 }) {
		t.Errorf("failing %q: the array is left with %v and %v", s.fail, a.Attributes(), vals.Data)
	}
}

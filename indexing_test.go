package zarr

import (
	"context"
	"slices"
	"testing"
)

type indexCountingGrid struct {
	chunkGrid
	calls int
}

func (g *indexCountingGrid) index(dim int, pos uint64) uint64 {
	g.calls++
	return g.chunkGrid.index(dim, pos)
}

func TestOrthoTasksStopPlanning(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	g := &indexCountingGrid{chunkGrid: regularGrid{1, 1}}
	sel := []dimSel{{step: 1, count: 256}, {step: 1, count: 256}}
	n := 0
	for task := range orthoTasks(ctx, g, sel) {
		n++
		if !slices.Equal(task.coords, []uint64{0, 0}) || g.calls != 2 {
			t.Fatalf("first chunk %v after %d index calls", task.coords, g.calls)
		}
		cancel()
	}
	if n != 1 || g.calls != 2 {
		t.Fatalf("planned %d tasks and made %d index calls after cancellation", n, g.calls)
	}

	g.calls = 0
	sel[1].count = 0
	for range orthoTasks(context.Background(), g, sel) {
		t.Fatal("an empty last axis yielded a task")
	}
	if g.calls != 0 {
		t.Fatalf("an empty selection made %d index calls", g.calls)
	}
}

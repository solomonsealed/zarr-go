package zarr

import (
	"context"
	"errors"
	"slices"
	"testing"
)

func TestStreamChunksClipAndFill(t *testing.T) {
	ctx := context.Background()
	a, err := CreateArray(ctx, NewMemoryStore(), "a", ArraySpec{
		Shape: []uint64{4, 6}, ChunkShape: []uint64{1, 2}, ShardShape: []uint64{2, 4}, DataType: "uint8",
	}, nil)
	must(t, err)
	row, err := FromSlice([]uint64{1, 3}, []uint8{3, 4, 5})
	must(t, err)
	must(t, a.Write(ctx, []uint64{1, 1}, row))

	var got []RegionChunk
	for chunk, err := range a.StreamChunks(ctx, []uint64{1, 1}, []uint64{2, 4}) {
		must(t, err)
		got = append(got, chunk)
	}
	want := []struct {
		start, shape []uint64
		data         []byte
	}{
		{[]uint64{1, 1}, []uint64{1, 3}, []byte{3, 4, 5}},
		{[]uint64{1, 4}, []uint64{1, 1}, []byte{0}},
		{[]uint64{2, 1}, []uint64{1, 3}, []byte{0, 0, 0}},
		{[]uint64{2, 4}, []uint64{1, 1}, []byte{0}},
	}
	if len(got) != len(want) {
		t.Fatalf("got %d chunks, want %d", len(got), len(want))
	}
	for i, chunk := range got {
		w := want[i]
		if !slices.Equal(chunk.Start, w.start) || !slices.Equal(chunk.Values.Shape, w.shape) ||
			!slices.Equal(chunk.Values.Data, w.data) {
			t.Errorf("chunk %d: got %v %v %v, want %v %v %v",
				i, chunk.Start, chunk.Values.Shape, chunk.Values.Data, w.start, w.shape, w.data)
		}
	}
}

type streamSource struct {
	requests int
	err      error
}

func (s *streamSource) GetChunk(context.Context, []uint64, ByteRange) ([]byte, bool, error) {
	s.requests++
	return nil, false, s.err
}

func TestStreamChunksErrors(t *testing.T) {
	spec := ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{1}, DataType: "uint8"}
	docs, err := spec.Documents()
	must(t, err)
	readErr := errors.New("read failed")
	source := &streamSource{err: readErr}
	a, err := NewArray(docs["zarr.json"], source, nil)
	must(t, err)
	for _, start := range []uint64{4, 0} {
		n := 0
		for _, err := range a.StreamChunks(context.Background(), []uint64{start}, []uint64{2}) {
			n++
			if err == nil || errors.Is(err, readErr) != (start == 0) {
				t.Fatalf("start %d: unexpected error %v", start, err)
			}
		}
		if n != 1 {
			t.Fatalf("start %d: yielded %d times, want one error", start, n)
		}
	}
	if source.requests != 1 {
		t.Fatalf("read %d chunks, want 1", source.requests)
	}
}

func TestStreamChunksStop(t *testing.T) {
	spec := ArraySpec{Shape: []uint64{1 << 40}, ChunkShape: []uint64{1}, DataType: "uint8"}
	docs, err := spec.Documents()
	must(t, err)
	source := &streamSource{}
	a, err := NewArray(docs["zarr.json"], source, nil)
	must(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	start, count := []uint64{0}, spec.Shape
	for _, err := range a.StreamChunks(ctx, start, count) {
		must(t, err)
		break
	}
	if source.requests != 1 {
		t.Fatalf("early break read %d chunks, want 1", source.requests)
	}
	for range a.StreamChunks(ctx, start, []uint64{0}) {
		t.Fatal("empty region yielded a chunk")
	}
	n := 0
	for _, err := range a.StreamChunks(ctx, start, count) {
		n++
		if n == 1 {
			must(t, err)
			cancel()
		} else if !errors.Is(err, context.Canceled) {
			t.Fatalf("got %v, want context.Canceled", err)
		}
	}
	if n != 2 || source.requests != 2 {
		t.Fatalf("canceled stream yielded %d times and read %d chunks", n, source.requests)
	}
}

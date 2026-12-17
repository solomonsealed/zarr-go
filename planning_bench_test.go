package zarr

import (
	"context"
	"errors"
	"testing"
)

var errFirstChunk = errors.New("test stopped after the first chunk request")

type firstChunkSource struct{}

func (firstChunkSource) GetChunk(context.Context, []uint64, ByteRange) ([]byte, bool, error) {
	return nil, false, errFirstChunk
}

func BenchmarkChunkPlanning(b *testing.B) {
	spec := ArraySpec{
		Shape: []uint64{256, 256}, ChunkShape: []uint64{1, 1},
		DataType: "uint8",
	}
	docs, err := spec.Documents()
	if err != nil {
		b.Fatal(err)
	}
	a, err := NewArray(docs["zarr.json"], firstChunkSource{}, &Options{Concurrency: 1})
	if err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	b.Run("first-request", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := a.ReadAll(ctx); !errors.Is(err, errFirstChunk) {
				b.Fatal(err)
			}
		}
	})
	b.Run("empty-last-axis", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := a.Get(ctx, All(), Slice(0, 0)); err != nil {
				b.Fatal(err)
			}
		}
	})
}

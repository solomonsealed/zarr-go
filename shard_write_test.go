package zarr

import (
	"context"
	"testing"
)

// shardSink keeps the one shard it is given without copying it, as a client
// that uploads it would.
type shardSink struct{ shard []byte }

func (s *shardSink) GetChunk(_ context.Context, _ []uint64, r ByteRange) ([]byte, bool, error) {
	if s.shard == nil {
		return nil, false, nil
	}
	b, err := r.Slice(s.shard)
	return b, true, err
}

func (s *shardSink) SetChunk(_ context.Context, _ []uint64, d []byte) error { s.shard = d; return nil }

func (s *shardSink) DeleteChunk(context.Context, []uint64) error { s.shard = nil; return nil }

// Writing a whole shard allocates its inner chunks and the shard, and writing
// one inner chunk the new shard. It was up to eight times the shard, because
// the shard grew with each inner chunk (#132).
func TestShardWriteAllocates(t *testing.T) {
	const side, inner = 1024, 128
	whole := []uint64{side, side}
	vals := make([]float32, side*side)
	for i := range vals {
		vals[i] = float32(i + 1)
	}
	for _, location := range []string{"end", "start"} {
		doc, err := ArraySpec{Shape: whole, ChunkShape: []uint64{inner, inner}, ShardShape: whole, DataType: "float32", Compressors: []CodecSpec{}, IndexLocation: location}.Metadata()
		must(t, err)
		sink := &shardSink{}
		a, err := NewArray(doc, sink, nil)
		must(t, err)
		write := func(side uint64) uint64 {
			return allocated(func() {
				must(t, WriteFrom(t.Context(), a, []uint64{0, 0}, []uint64{side, side}, vals[:side*side]))
			})
		}
		all, size := write(side), uint64(len(sink.shard))
		if all > size*5/2 {
			t.Errorf("index at the %s: writing a shard of %d bytes allocates %d", location, size, all)
		}
		if one := write(inner); one > size*3/2 {
			t.Errorf("index at the %s: writing one inner chunk of a shard of %d bytes allocates %d", location, size, one)
		}
	}
}

// A shard without inner chunks is not stored. One with an inner chunk that a
// codec has encoded to nothing is.
func TestAssembleShard(t *testing.T) {
	a, err := CreateArray(t.Context(), NewMemoryStore(), "a", ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{1}, ShardShape: []uint64{2}, DataType: "uint8"}, nil)
	must(t, err)
	s, grid := a.pipe.sharding(), []uint64{2}
	if shard, err := s.assemble(t.Context(), grid, make([][]byte, 2), make([]bool, 2)); shard != nil || err != nil {
		t.Errorf("no inner chunk: %x, %v", shard, err)
	}
	shard, err := s.assemble(t.Context(), grid, [][]byte{{}, nil}, []bool{true, false})
	if err != nil || len(shard) != 2*16+4 {
		t.Errorf("an empty inner chunk: %x, %v", shard, err)
	}
}

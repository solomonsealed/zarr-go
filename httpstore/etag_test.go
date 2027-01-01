package httpstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// With Options.ShardIndexCacheBytes, reads of parts of a shard ask for its
// index once, as long as the server's ETags say that it is the same shard.
func TestShardIndexByETag(t *testing.T) {
	ctx := context.Background()
	const chunks, size = 16, 8
	for _, c := range []struct {
		name, etag string // with the value's hash
		kept       bool
	}{
		{"strong", `"%x"`, true},
		{"weak", `W/"%x"`, false}, // can be the same for other bytes
		{"none", "", false},
	} {
		mem := zarr.NewMemoryStore()
		var requests atomic.Int64
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			requests.Add(1)
			v, ok, _ := mem.Get(r.Context(), strings.TrimPrefix(r.URL.Path, "/bucket/"), zarr.ByteRange{})
			if !ok {
				http.NotFound(w, r)
				return
			}
			if c.etag != "" {
				w.Header().Set("ETag", fmt.Sprintf(c.etag, sha256.Sum256(v)))
			}
			http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(v))
		}))
		defer srv.Close()
		w, err := zarr.CreateArray(ctx, mem, "a", zarr.ArraySpec{Shape: []uint64{chunks * size}, ChunkShape: []uint64{size}, ShardShape: []uint64{chunks * size}, DataType: "uint8"}, nil)
		if err != nil {
			t.Fatal(err)
		}
		plain, err := New(srv.URL+"/bucket", nil)
		if err != nil {
			t.Fatal(err)
		}
		for name, s := range map[string]zarr.Store{"HTTP": plain, "S3": NewS3(S3Config{Bucket: "bucket", Endpoint: srv.URL}, nil)} {
			a, err := zarr.OpenArray(ctx, s, "a", &zarr.Options{ShardIndexCacheBytes: 1 << 20})
			if err != nil {
				t.Fatal(err)
			}
			for round := range 2 { // the second one after another program has rewritten the shard
				vals := make([]uint8, chunks*size)
				for i := range vals {
					vals[i] = uint8(i>>round + 1)
				}
				if err := zarr.WriteFrom(ctx, w, []uint64{0}, []uint64{chunks * size}, vals); err != nil {
					t.Fatal(err)
				}
				requests.Store(0)
				for i := range uint64(chunks) {
					got, err := zarr.ReadSlice[uint8](ctx, a, []uint64{i * size}, []uint64{size})
					if err != nil || !bytes.Equal(got, vals[i*size:(i+1)*size]) {
						t.Fatalf("%s, %s ETag: read %v, %v, want %v", name, c.name, got, err, vals[i*size:(i+1)*size])
					}
				}
				want := int64(2 * chunks)
				if c.kept {
					// The index once, and in the second round one request for
					// an inner chunk of a shard that is no longer there.
					want = int64(chunks + 1 + round)
				}
				if n := requests.Load(); n != want {
					t.Errorf("%s, %s ETag, round %d: %d requests for %d inner chunks, want %d", name, c.name, round, n, chunks, want)
				}
			}
		}
	}
}

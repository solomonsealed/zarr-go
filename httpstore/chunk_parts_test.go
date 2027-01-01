package httpstore

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// Single elements of an uncompressed chunk of 2 MiB take one short request
// each, if the server has ranges, and are read all the same if it has none.
func TestChunkParts(t *testing.T) {
	ctx := context.Background()
	const size, at = 2 << 20, 3 << 19
	mem := zarr.NewMemoryStore()
	a, err := zarr.CreateArray(ctx, mem, "a", zarr.ArraySpec{Shape: []uint64{size}, DataType: "uint8", Compressors: []zarr.CodecSpec{}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	vals := make([]uint8, size)
	for i := range vals {
		vals[i] = uint8(i%251) + 1
	}
	if err := zarr.WriteFrom(ctx, a, []uint64{0}, []uint64{size}, vals); err != nil {
		t.Fatal(err)
	}
	parts := []string{"bytes=1572864-1572864", "bytes=1572865-1572865", "bytes=1572866-1572866"}
	inVain := []string{parts[0], "", "", ""}
	for _, c := range []struct {
		name            string
		ranges, length  bool  // what the server supports, and tells
		maxIgnoredRange int64 // of an HTTP store
		s3              bool
		want            []string // the ranges that three reads ask for
	}{
		{"HTTP", true, true, 0, false, parts},
		{"S3", true, true, 0, true, parts},
		{"HTTP, ranges ignored", false, true, 0, false, parts},
		{"HTTP, ranges ignored, no length", false, false, 0, false, inVain},
		{"HTTP, ranges ignored, chunk too long", false, true, 1 << 20, false, inVain},
		{"S3, ranges ignored", false, true, 0, true, parts},
	} {
		var asked []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			v, ok, _ := mem.Get(r.Context(), strings.TrimPrefix(r.URL.Path, "/bucket/"), zarr.ByteRange{})
			if !ok {
				http.NotFound(w, r)
				return
			}
			asked = append(asked, r.Header.Get("Range"))
			if c.ranges {
				http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(v))
				return
			}
			if c.length {
				w.Header().Set("Content-Length", strconv.Itoa(len(v)))
			}
			w.Write(v)
		}))
		defer srv.Close()
		var s zarr.Store = NewS3(S3Config{Bucket: "bucket", Endpoint: srv.URL}, nil)
		if !c.s3 {
			h, err := New(srv.URL+"/bucket", nil)
			if err != nil {
				t.Fatal(err)
			}
			h.MaxIgnoredRange = c.maxIgnoredRange
			s = h
		}
		a, err := zarr.OpenArray(ctx, s, "a", nil)
		if err != nil {
			t.Fatal(err)
		}
		asked = nil
		for i := range uint64(3) {
			got, err := zarr.ReadSlice[uint8](ctx, a, []uint64{at + i}, []uint64{1})
			if err != nil || got[0] != vals[at+i] {
				t.Errorf("%s: read %v, %v, want %d", c.name, got, err, vals[at+i])
			}
		}
		if !slices.Equal(asked, c.want) {
			t.Errorf("%s: asked for %q, want %q", c.name, asked, c.want)
		}
	}
}

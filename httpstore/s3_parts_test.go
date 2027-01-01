package httpstore

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// partsS3 is a bucket with one object. It answers after 10 ms and then sends a
// byte each millisecond over every connection, which a synctest bubble times
// exactly.
type partsS3 struct {
	mu        sync.Mutex
	value     []byte
	ranges    []string // of the requests
	now, most int      // answers in progress
	noIfMatch bool     // the header If-Match is ignored
	// change, if set, changes the answer to request n, counted from 0.
	change func(n int, resp *http.Response) error
}

type partsBody struct {
	io.Reader
	ctx  context.Context
	done func()
}

func (b *partsBody) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p[:min(len(p), 10)])
	time.Sleep(time.Duration(n) * time.Millisecond)
	if b.ctx.Err() != nil {
		return n, b.ctx.Err()
	}
	return n, err
}

func (b *partsBody) Close() error { b.done(); return nil }

func (s *partsS3) RoundTrip(r *http.Request) (*http.Response, error) {
	s.mu.Lock()
	n := len(s.ranges)
	s.ranges = append(s.ranges, r.Header.Get("Range"))
	s.now++
	s.most = max(s.most, s.now)
	s.mu.Unlock()
	done := sync.OnceFunc(func() { s.mu.Lock(); s.now--; s.mu.Unlock() })
	time.Sleep(10 * time.Millisecond)
	if r.Context().Err() != nil {
		done()
		return nil, r.Context().Err()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.noIfMatch {
		r.Header.Del("If-Match")
	}
	w := httptest.NewRecorder()
	w.Header().Set("ETag", etagOf(s.value))
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(s.value))
	resp := w.Result()
	resp.Body = &partsBody{resp.Body, r.Context(), done}
	if s.change != nil {
		if err := s.change(n, resp); err != nil {
			s.now--
			return nil, err
		}
	}
	return resp, nil
}

func etagOf(v []byte) string { return fmt.Sprintf(`"%x-%d"`, v[:min(len(v), 1)], len(v)) }

// version returns a value of n bytes whose first byte is v.
func version(v byte, n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = v + byte(i) + byte(i>>8)
	}
	return b
}

// store returns a store that reads values of 200 bytes or more in parts of 100.
func (s *partsS3) store() *S3 {
	st := NewS3(S3Config{Bucket: "b", Endpoint: "http://s3.test"}, &http.Client{Transport: s})
	st.partSize = 100
	return st
}

// A large value is read over several connections at a time, which took 1.01 s
// for the one of 1000 bytes. A small one takes one request without a range.
func TestS3ValuesInParts(t *testing.T) {
	for _, tc := range []struct {
		size, requests int
		took           time.Duration
	}{
		{0, 1, 10 * time.Millisecond},
		{1, 1, 11 * time.Millisecond},
		{199, 1, 209 * time.Millisecond},
		{200, 2, 120 * time.Millisecond},
		{201, 3, 120 * time.Millisecond},
		{1000, 10, 120 * time.Millisecond},
		{1701, 18, 230 * time.Millisecond}, // 16 at once beside the first
		{4000, 38, 340 * time.Millisecond},
	} {
		t.Run(fmt.Sprint(tc.size), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				s := &partsS3{value: version(1, tc.size)}
				start := time.Now()
				got, ok, err := s.store().Get(t.Context(), "x", zarr.ByteRange{})
				if err != nil || !ok || !bytes.Equal(got, s.value) {
					t.Fatalf("got %d bytes, %v, %v", len(got), ok, err)
				}
				if took := time.Since(start); len(s.ranges) != tc.requests || took > tc.took {
					t.Errorf("%d requests in %v, want %d in %v", len(s.ranges), took, tc.requests, tc.took)
				}
				if s.ranges[0] != "" || s.most > 17 || s.now > 0 {
					t.Errorf("requests for %q, %d at once, %d left open", s.ranges, s.most, s.now)
				}
			})
		})
	}
}

// Whatever happens to a request for a part, the value is whole and of one
// version, at the cost of one more request.
func TestS3PartFailures(t *testing.T) {
	old, replaced := version(1, 1000), version(2, 1234)
	for name, change := range map[string]func(s *partsS3, resp *http.Response) error{
		"no answer": func(*partsS3, *http.Response) error { return errInjected },
		"busy": func(_ *partsS3, resp *http.Response) error {
			resp.StatusCode = http.StatusServiceUnavailable
			return nil
		},
		"range ignored": func(_ *partsS3, resp *http.Response) error { resp.StatusCode = http.StatusOK; return nil },
		"other version": func(_ *partsS3, resp *http.Response) error { resp.Header.Set("ETag", etagOf(replaced)); return nil },
		"no version":    func(_ *partsS3, resp *http.Response) error { resp.Header.Del("ETag"); return nil },
		"other range": func(_ *partsS3, resp *http.Response) error {
			resp.Header.Set("Content-Range", "bytes 0-99/1000")
			return nil
		},
		"cut off": func(_ *partsS3, resp *http.Response) error {
			resp.Body.(*partsBody).Reader = strings.NewReader("short")
			return nil
		},
		"replaced":                   func(s *partsS3, _ *http.Response) error { s.value = replaced; return nil },
		"replaced, If-Match ignored": func(s *partsS3, _ *http.Response) error { s.value, s.noIfMatch = replaced, true; return nil },
	} {
		for at := 1; at < 10; at++ {
			synctest.Test(t, func(t *testing.T) {
				s := &partsS3{value: old}
				s.change = func(n int, resp *http.Response) error {
					if n != at || resp.StatusCode != http.StatusPartialContent {
						return nil
					}
					return change(s, resp)
				}
				got, ok, err := s.store().Get(t.Context(), "x", zarr.ByteRange{})
				if err != nil || !ok || !bytes.Equal(got, old) && !bytes.Equal(got, replaced) {
					t.Errorf("%s, request %d: got %d bytes, %v, %v", name, at, len(got), ok, err)
				}
				if len(s.ranges) > 11 || s.now > 0 {
					t.Errorf("%s, request %d: %d requests, %d left open", name, at, len(s.ranges), s.now)
				}
			})
		}
	}
}

// A server that does not say that it sends ranges, or which version of a value
// it sends, gets one request for it. So does one that announces a length that
// no buffer should be made for.
func TestS3WithoutParts(t *testing.T) {
	for name, change := range map[string]func(resp *http.Response){
		"no Accept-Ranges": func(resp *http.Response) { resp.Header.Del("Accept-Ranges") },
		"no ETag":          func(resp *http.Response) { resp.Header.Del("ETag") },
		"weak ETag":        func(resp *http.Response) { resp.Header.Set("ETag", `W/"1"`) },
		"encoded":          func(resp *http.Response) { resp.Header.Set("Content-Encoding", "br") },
		"unknown length":   func(resp *http.Response) { resp.ContentLength = -1 },
		"absurd length":    func(resp *http.Response) { resp.ContentLength = 1 << 50 },
	} {
		synctest.Test(t, func(t *testing.T) {
			s := &partsS3{value: version(1, 1000), change: func(_ int, resp *http.Response) error { change(resp); return nil }}
			got, ok, err := s.store().Get(t.Context(), "x", zarr.ByteRange{})
			if err != nil || !ok || !bytes.Equal(got, s.value) || len(s.ranges) != 1 {
				t.Errorf("%s: got %d bytes, %v, %v with %d requests", name, len(got), ok, err, len(s.ranges))
			}
		})
	}
}

// All calls together have up to 16 requests for parts in progress, and a call
// that is canceled leaves none.
func TestS3PartsAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &partsS3{value: version(1, 1000)}
		st := s.store()
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		var wg sync.WaitGroup
		for i := range 30 {
			wg.Go(func() {
				time.Sleep(time.Duration(i) * 50 * time.Millisecond)
				got, ok, err := st.Get(ctx, "x", zarr.ByteRange{})
				if ctx.Err() != nil && errors.Is(err, context.DeadlineExceeded) {
					return
				}
				if err != nil || !ok || !bytes.Equal(got, s.value) {
					t.Errorf("got %d bytes, %v, %v", len(got), ok, err)
				}
			})
		}
		wg.Wait()
		if s.most > 30+partsAtOnce || s.now > 0 || len(st.slots) > 0 {
			t.Errorf("%d requests at once, %d left open, %d slots taken", s.most, s.now, len(st.slots))
		}
	})
}

// A client that is limited to one connection to a host reads a large value,
// although the first answer to it is still coming when the parts are asked
// for.
func TestS3PartsOneConnection(t *testing.T) {
	want := version(1, 1<<20)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("ETag", etagOf(want))
		http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(want))
	}))
	defer srv.Close()
	tr := &http.Transport{MaxConnsPerHost: 1}
	defer tr.CloseIdleConnections()
	st := NewS3(S3Config{Bucket: "b", Endpoint: srv.URL}, &http.Client{Transport: tr})
	st.partSize = 100_000
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	got, ok, err := st.Get(ctx, "x", zarr.ByteRange{})
	if err != nil || !ok || !bytes.Equal(got, want) {
		t.Errorf("got %d bytes, %v, %v", len(got), ok, err)
	}
}

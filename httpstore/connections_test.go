package httpstore

import (
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// countedRequests counts the requests that a transport sends.
type countedRequests struct {
	http.RoundTripper
	n atomic.Int64
}

func (c *countedRequests) RoundTrip(r *http.Request) (*http.Response, error) {
	c.n.Add(1)
	return c.RoundTripper.RoundTrip(r)
}

// Without a client, the connections of requests sent together are kept for
// the next ones. A client or transport of the program's own is used as it is,
// also one that it sets after it made the store.
func TestIdleConnectionsKept(t *testing.T) {
	const together, rounds = 16, 10
	var conns atomic.Int64
	var arrived sync.WaitGroup // no request is answered before all of its round are there
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		arrived.Done()
		arrived.Wait()
		w.Write([]byte("0123456789"))
	}))
	srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		if s == http.StateNew {
			conns.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()
	read := func(s zarr.Store) {
		t.Helper()
		for range rounds {
			arrived.Add(together)
			var wg sync.WaitGroup
			for range together {
				wg.Go(func() {
					if _, _, err := s.Get(t.Context(), "x", zarr.ByteRange{}); err != nil {
						t.Error(err)
					}
				})
			}
			wg.Wait()
		}
	}
	stores := func(client *http.Client) map[string]zarr.Store {
		h, err := New(srv.URL, client)
		if err != nil {
			t.Fatal(err)
		}
		o, _, err := NewObject(srv.URL+"/x", client)
		if err != nil {
			t.Fatal(err)
		}
		return map[string]zarr.Store{"New": h, "NewObject": o, "NewS3": NewS3(S3Config{Bucket: "b", Endpoint: srv.URL}, client)}
	}
	for name, s := range stores(nil) {
		conns.Store(0)
		read(s)
		// 2 idle connections make 142. The transport may give up a few.
		if n := conns.Load(); n > 2*together {
			t.Errorf("%s: %d connections for %d rounds of %d requests", name, n, rounds, together)
		}
	}

	std := http.DefaultTransport
	defer func() { http.DefaultTransport, http.DefaultClient.Transport = std, nil }()
	own := &countedRequests{RoundTripper: std}
	for _, c := range []struct {
		name   string
		client *http.Client
		set    func()
	}{
		{"client", &http.Client{Transport: own}, func() {}},
		{"http.DefaultClient.Transport", nil, func() { http.DefaultClient.Transport = own }},
		{"http.DefaultTransport", nil, func() { http.DefaultTransport, http.DefaultClient.Transport = own, nil }},
	} {
		ss := stores(c.client)
		c.set()
		for name, s := range ss {
			own.n.Store(0)
			read(s)
			if n := own.n.Load(); n != rounds*together {
				t.Errorf("%s: %d of %d requests went through the program's own %s", name, n, rounds*together, c.name)
			}
		}
	}
}

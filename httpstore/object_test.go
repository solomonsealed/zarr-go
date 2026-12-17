package httpstore

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// Every read of an object goes to exactly its URL: the path escaped as it
// was given, and the query, which may name a version or hold a signature.
func TestHTTPObject(t *testing.T) {
	ctx := context.Background()
	var uris []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		uris = append(uris, r.RequestURI)
		http.ServeContent(w, r, "", time.Time{}, strings.NewReader("0123456789"))
	}))
	defer srv.Close()
	for _, tc := range []struct{ url, key, want string }{
		{"/dem/tile.tif", "tile.tif", "/dem/tile.tif"},
		{"/dem/tile.tif?versionId=123", "tile.tif", "/dem/tile.tif?versionId=123"},
		{"/dem/a%20b.tif", "a b.tif", "/dem/a%20b.tif"},
		{"/a%2Fb/c%2fd%7E%2a.tif?X-Amz-Signature=x%2Fy%3D&versionId=7&flag", "c/d~*.tif", "/a%2Fb/c%2fd%7E%2a.tif?X-Amz-Signature=x%2Fy%3D&versionId=7&flag"},
		{"/dem/tile.tif?v=1#part", "tile.tif", "/dem/tile.tif?v=1"},
		{"/dem/?id=5", "", "/dem/?id=5"},
	} {
		s, key, err := NewObject(srv.URL+tc.url, nil)
		if err != nil {
			t.Fatal(err)
		}
		if key != tc.key {
			t.Errorf("%s: key %q, want %q", tc.url, key, tc.key)
		}
		uris = nil
		for _, r := range []struct {
			r    zarr.ByteRange
			want string
		}{{zarr.ByteRange{}, "0123456789"}, {zarr.ByteRange{Offset: 3, Length: 4}, "3456"}, {zarr.ByteRange{Offset: -2}, "89"}} {
			if got, ok, err := s.Get(ctx, key, r.r); err != nil || !ok || string(got) != r.want {
				t.Errorf("%s: Get(%v) = %q, %v, %v", tc.url, r.r, got, ok, err)
			}
		}
		for _, other := range []string{"other", "dem/" + key, key + "/zarr.json"} {
			if _, ok, err := s.Get(ctx, other, zarr.ByteRange{}); ok || err != nil {
				t.Errorf("%s: Get(%q) = %v, %v", tc.url, other, ok, err)
			}
		}
		if len(uris) != 3 {
			t.Errorf("%s: %d requests, want 3", tc.url, len(uris))
		}
		for _, u := range uris {
			if u != tc.want {
				t.Errorf("%s: requested %s, want %s", tc.url, u, tc.want)
			}
		}
	}

	for _, u := range []string{"ftp://host/x", "http:opaque", "https:///no-host", "relative/path"} {
		if _, _, err := NewObject(u, nil); err == nil {
			t.Errorf("NewObject(%q) accepted", u)
		}
	}
	if _, _, err := NewObject("http://user:pw@[::1/x?sig=secret", nil); err == nil || strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), "pw") {
		t.Errorf("invalid URL: %v", err)
	}
}

// Errors name the URL without its user info or the values of its query,
// which can be secrets.
func TestHTTPRedactedErrors(t *testing.T) {
	ctx := context.Background()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
		if key == "whole" { // ignoring Range
			w.Write([]byte("0123456789"))
			return
		}
		misbehave(w, r, strings.ReplaceAll(key, "_", "/"))
	}))
	defer srv.Close()
	userURL := strings.Replace(srv.URL, "://", "://user:pw@", 1)
	object := func(name string, client *http.Client) zarr.Store {
		s, key, err := NewObject(userURL+"/d/"+name+"?X-Amz-Signature=secret&versionId=7", client)
		if err != nil || key != name {
			t.Fatal(key, err)
		}
		return s
	}
	hierarchy, err := New(userURL+"/d/", nil)
	if err != nil {
		t.Fatal(err)
	}
	broken := &http.Client{Transport: failingTransport{}}
	var he *HTTPError
	for _, tc := range []struct {
		name string
		s    zarr.Store
		key  string
		r    zarr.ByteRange
		show string // what the error shows of the URL, if it does
	}{
		{"403", object("status_403", nil), "status_403", zarr.ByteRange{}, "/d/status_403?X-Amz-Signature=…&versionId=…"},
		{"Content-Range", object("bad-range", nil), "bad-range", zarr.ByteRange{Offset: 5}, "/d/bad-range?X-Amz-Signature=…&versionId=…"},
		{"transport", object("v", broken), "v", zarr.ByteRange{}, "/d/v?X-Amz-Signature=…&versionId=…"},
		{"ignored range", object("whole", nil), "whole", zarr.ByteRange{Offset: 20, Length: 5}, ""},
		{"short 206", object("unsized", nil), "unsized", zarr.ByteRange{Offset: 5, Length: 10}, "/d/unsized?X-Amz-Signature=…&versionId=…"},
		{"416", object("status_416", nil), "status_416", zarr.ByteRange{Offset: 20}, "/d/status_416?X-Amz-Signature=…&versionId=…"},
		{"hierarchy", hierarchy, "status_503", zarr.ByteRange{}, "/d/status_503"},
	} {
		_, _, err := tc.s.Get(ctx, tc.key, tc.r)
		if err == nil {
			t.Errorf("%s: no error", tc.name)
			continue
		}
		msg := err.Error()
		if strings.Contains(msg, "secret") || strings.Contains(msg, "pw") || tc.show != "" && !strings.Contains(msg, strings.TrimPrefix(srv.URL, "http://")+tc.show) {
			t.Errorf("%s: %s", tc.name, msg)
		}
		if tc.name == "transport" && !errors.Is(err, errInjected) {
			t.Errorf("%s: %v does not wrap the transport's error", tc.name, err)
		}
		if (tc.name == "short 206" || tc.name == "416") && !errors.Is(err, zarr.ErrOutOfRange) {
			t.Errorf("%s: %v is not a RangeError", tc.name, err)
		}
		if errors.As(err, &he) && (strings.Contains(he.URL, "secret") || strings.Contains(he.URL, "pw")) {
			t.Errorf("%s: HTTPError.URL %s", tc.name, he.URL)
		}
	}
}

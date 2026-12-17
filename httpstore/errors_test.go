package httpstore

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

var errInjected = errors.New("injected transport failure")

// failingTransport fails every request.
type failingTransport struct{}

func (failingTransport) RoundTrip(*http.Request) (*http.Response, error) { return nil, errInjected }

// misbehave serves the key of each request in a way that goes wrong:
// "status/N" answers with status N, "short" breaks off its body,
// "clamped" sends bytes 5-9 of 10 whatever was asked, "unsized" the same
// without the size, "bad-range" an unreadable Content-Range, "no-range" 3
// bytes without one. Other keys are served as "0123456789", honouring
// ranges.
func misbehave(w http.ResponseWriter, r *http.Request, key string) {
	switch {
	case strings.HasPrefix(key, "status/"):
		var code int
		fmt.Sscan(strings.TrimPrefix(key, "status/"), &code)
		http.Error(w, "<Error><Code>Boom</Code>"+strings.Repeat(".", 400)+"</Error>", code)
	case key == "short":
		w.Header().Set("Content-Length", "10")
		w.Write([]byte("012"))
	case key == "clamped" || key == "unsized":
		size := "10"
		if key == "unsized" {
			size = "*"
		}
		w.Header().Set("Content-Range", "bytes 5-9/"+size)
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte("56789"))
	case key == "bad-range":
		w.Header().Set("Content-Range", "bytes 9-5/10")
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte("56789"))
	case key == "no-range":
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte("567"))
	default:
		http.ServeContent(w, r, key, time.Time{}, strings.NewReader("0123456789"))
	}
}

// getErrors checks how a store reads the keys misbehave serves.
func getErrors(t *testing.T, s zarr.Store) {
	t.Helper()
	ctx := context.Background()
	for _, tc := range []struct {
		key  string
		r    zarr.ByteRange
		want string // "!" for an error, "range" for a *zarr.RangeError
	}{
		{"v", zarr.ByteRange{Offset: 3, Length: 4}, "3456"},
		{"v", zarr.ByteRange{Offset: 7}, "789"},
		{"v", zarr.ByteRange{Offset: -2}, "89"},
		{"v", zarr.ByteRange{Offset: 10}, ""},
		// Servers shorten ranges past the end and refuse those starting
		// past it (416); other stores refuse both.
		{"v", zarr.ByteRange{Offset: 5, Length: 10}, "range"},
		{"v", zarr.ByteRange{Offset: -20}, "range"},
		{"v", zarr.ByteRange{Offset: 20}, "range"},
		{"unsized", zarr.ByteRange{Offset: 5, Length: 10}, "range"},
		{"unsized", zarr.ByteRange{Offset: 5}, "56789"},
		{"status/416", zarr.ByteRange{Offset: 1}, "range"},
		{"clamped", zarr.ByteRange{Offset: 4, Length: 5}, "!"},
		{"clamped", zarr.ByteRange{Offset: 5}, "56789"},
		{"clamped", zarr.ByteRange{}, "!"},
		{"bad-range", zarr.ByteRange{Offset: 5}, "!"},
		{"no-range", zarr.ByteRange{Offset: 5, Length: 3}, "567"},
		{"no-range", zarr.ByteRange{Offset: -4}, "!"},
		{"short", zarr.ByteRange{}, "!"},
		{"short", zarr.ByteRange{Offset: 1, Length: 5}, "!"},
		{"status/500", zarr.ByteRange{}, "!"},
		{"status/403", zarr.ByteRange{Offset: 1}, "!"},
	} {
		got, ok, err := s.Get(ctx, tc.key, tc.r)
		var re *zarr.RangeError
		switch tc.want {
		case "!":
			if err == nil || errors.As(err, &re) || errors.Is(err, zarr.ErrOutOfRange) {
				t.Errorf("Get(%s, %v) = %q, %v, want an error other than a RangeError", tc.key, tc.r, got, err)
			}
		case "range":
			if !ok || !errors.As(err, &re) || re.Range != tc.r || !errors.Is(err, zarr.ErrOutOfRange) {
				t.Errorf("Get(%s, %v) = %q, %v, %v, want a RangeError", tc.key, tc.r, got, ok, err)
			}
		default:
			if err != nil || !ok || string(got) != tc.want {
				t.Errorf("Get(%s, %v) = %q, %v, %v, want %q", tc.key, tc.r, got, ok, err, tc.want)
			}
		}
	}
}

// A range outside a value is a *zarr.RangeError with the value's size,
// as from a MemoryStore, though servers shorten a range that runs past the
// end (206) and refuse one that starts past it (416); a server that does
// not give the size gives a Size of -1 (#49).
func TestRangeErrors(t *testing.T) {
	ctx := context.Background()
	mem := zarr.NewMemoryStore()
	mem.Set(ctx, "v", []byte("0123456789"))
	mem.Set(ctx, "empty", nil)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := strings.TrimPrefix(strings.TrimPrefix(r.URL.Path, "/root/"), "/bucket/")
		if v, ok, _ := mem.Get(r.Context(), key, zarr.ByteRange{}); ok {
			http.ServeContent(w, r, key, time.Time{}, bytes.NewReader(v))
			return
		}
		misbehave(w, r, key)
	}))
	defer srv.Close()
	hs, err := New(srv.URL+"/root", nil)
	if err != nil {
		t.Fatal(err)
	}
	stores := map[string]zarr.Store{"HTTP": hs, "S3": NewS3(S3Config{Bucket: "bucket", Endpoint: srv.URL}, nil)}
	for name, s := range stores {
		for _, tc := range []struct {
			key string
			r   zarr.ByteRange
		}{
			{"v", zarr.ByteRange{Offset: 3, Length: 7}},
			{"v", zarr.ByteRange{Offset: 3, Length: 8}},
			{"v", zarr.ByteRange{Offset: 9, Length: 100}},
			{"v", zarr.ByteRange{Offset: 1, Length: math.MaxInt64}},
			{"v", zarr.ByteRange{Offset: 10, Length: 1}},
			{"v", zarr.ByteRange{Offset: 11, Length: 1}},
			{"v", zarr.ByteRange{Offset: 10}},
			{"v", zarr.ByteRange{Offset: 11}},
			{"v", zarr.ByteRange{Offset: -10}},
			{"v", zarr.ByteRange{Offset: -11}},
			{"empty", zarr.ByteRange{Offset: 0, Length: 1}},
			{"empty", zarr.ByteRange{Offset: 1}},
		} {
			want, _, wantErr := mem.Get(ctx, tc.key, tc.r)
			got, ok, err := s.Get(ctx, tc.key, tc.r)
			var wantRE, gotRE *zarr.RangeError
			if errors.As(wantErr, &wantRE) {
				if !ok || !errors.As(err, &gotRE) || *gotRE != *wantRE || !errors.Is(err, zarr.ErrOutOfRange) {
					t.Errorf("%s: Get(%s, %v) = %v, %v, want %v", name, tc.key, tc.r, ok, err, wantErr)
				}
			} else if !ok || err != nil || !bytes.Equal(got, want) {
				t.Errorf("%s: Get(%s, %v) = %q, %v, %v, want %q", name, tc.key, tc.r, got, ok, err, want)
			}
		}
		for _, key := range []string{"unsized", "status/416"} {
			r := zarr.ByteRange{Offset: 5, Length: 10}
			_, ok, err := s.Get(ctx, key, r)
			var re *zarr.RangeError
			if !ok || !errors.As(err, &re) || *re != (zarr.RangeError{Range: r, Size: -1}) {
				t.Errorf("%s: Get(%s, %v) = %v, %v, want a RangeError without the size", name, key, r, ok, err)
			}
		}
	}
}

func TestHTTPErrors(t *testing.T) {
	ctx := context.Background()
	var auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		if r.URL.Path == "/root/gone" {
			http.Error(w, "gone", http.StatusGone)
			return
		}
		misbehave(w, r, strings.TrimPrefix(r.URL.Path, "/root/"))
	}))
	defer srv.Close()
	s, err := New(srv.URL+"/root/", nil)
	if err != nil {
		t.Fatal(err)
	}
	s.Header.Set("Authorization", "Bearer x")
	getErrors(t, s)
	if auth != "Bearer x" {
		t.Errorf("Authorization = %q", auth)
	}
	if _, ok, err := s.Get(ctx, "gone", zarr.ByteRange{}); ok || err != nil {
		t.Errorf("410: ok=%v err=%v", ok, err)
	}
	var he *HTTPError
	if _, _, err := s.Get(ctx, "status/503", zarr.ByteRange{}); !errors.As(err, &he) || he.Status != 503 || !strings.Contains(err.Error(), "Boom") {
		t.Errorf("503: %v", err)
	}

	for _, u := range []string{"ftp://host/x", "http://[::1", "relative/path", "http:opaque", "https:///no-host"} {
		if _, err := New(u, nil); err == nil {
			t.Errorf("New(%q) accepted", u)
		}
	}
	broken, _ := New(srv.URL, &http.Client{Transport: failingTransport{}})
	if _, _, err := broken.Get(ctx, "v", zarr.ByteRange{}); !errors.Is(err, errInjected) {
		t.Errorf("transport failure: %v", err)
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	if _, _, err := s.Get(done, "v", zarr.ByteRange{}); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: %v", err)
	}
}

func TestS3Errors(t *testing.T) {
	ctx := context.Background()
	var token string
	var listPages []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		token = r.Header.Get("x-amz-security-token")
		key := strings.TrimPrefix(r.URL.Path, "/bucket/")
		q := r.URL.Query()
		if q.Get("list-type") == "2" {
			key = strings.TrimSuffix(q.Get("prefix"), "/")
		}
		switch {
		case key == "pages":
			// Two pages, the second asked for with the first's token.
			listPages = append(listPages, q.Get("continuation-token"))
			if q.Get("continuation-token") == "" {
				fmt.Fprint(w, `<ListBucketResult><Contents><Key>pages/a</Key></Contents><IsTruncated>true</IsTruncated><NextContinuationToken>t1</NextContinuationToken></ListBucketResult>`)
			} else {
				fmt.Fprint(w, `<ListBucketResult><Contents><Key>pages/b</Key></Contents><IsTruncated>false</IsTruncated></ListBucketResult>`)
			}
		case key == "truncated":
			fmt.Fprint(w, `<ListBucketResult><Contents><Key>truncated/a</Key></Contents><IsTruncated>true</IsTruncated></ListBucketResult>`)
		case key == "not-xml":
			fmt.Fprint(w, `<ListBucketResult><Contents>`)
		case key == "missing" && r.Method == "DELETE":
			http.NotFound(w, r)
		case r.Method == "PUT" && key == "put":
			if r.ContentLength != 0 {
				http.Error(w, "want an empty body", http.StatusBadRequest)
			}
		default:
			misbehave(w, r, key)
		}
	}))
	defer srv.Close()
	cfg := S3Config{Bucket: "bucket", Endpoint: srv.URL, AccessKeyID: "AK", SecretAccessKey: "SK", SessionToken: "ST"}
	s := NewS3(cfg, nil)
	getErrors(t, s)
	if token != "ST" {
		t.Errorf("x-amz-security-token = %q", token)
	}

	if err := s.Set(ctx, "put", nil); err != nil {
		t.Errorf("Set(nil): %v", err)
	}
	if err := s.Delete(ctx, "missing"); err != nil {
		t.Errorf("Delete(missing): %v", err)
	}
	if keys, err := s.List(ctx, "pages/"); err != nil || strings.Join(keys, " ") != "pages/a pages/b" || strings.Join(listPages, ",") != ",t1" {
		t.Errorf("List over two pages = %v, %v (tokens %q)", keys, err, listPages)
	}
	if keys, err := s.List(ctx, "truncated/"); err == nil {
		t.Errorf("List without a continuation token = %v", keys)
	}
	if _, err := s.ListDir(ctx, "not-xml/"); err == nil {
		t.Error("ListDir of invalid XML accepted")
	}
	// Failures name the operation, the key and the status, and cut long
	// bodies short.
	for name, err := range map[string]error{
		"Set":     s.Set(ctx, "status/500", []byte("x")),
		"Delete":  s.Delete(ctx, "status/500"),
		"List":    second(s.List(ctx, "status/500/")),
		"ListDir": second(s.ListDir(ctx, "status/500/")),
	} {
		if err == nil || !strings.Contains(err.Error(), "status 500") || !strings.Contains(err.Error(), "Boom") || len(err.Error()) > 400 {
			t.Errorf("%s: %v", name, err)
		}
	}

	for name, s := range map[string]*S3{
		"transport": NewS3(cfg, &http.Client{Transport: failingTransport{}}),
		"endpoint":  NewS3(S3Config{Bucket: "bucket", Endpoint: "http://[::1"}, nil),
	} {
		_, _, getErr := s.Get(ctx, "k", zarr.ByteRange{})
		for op, err := range map[string]error{
			"Get":     getErr,
			"Set":     s.Set(ctx, "k", []byte("x")),
			"Delete":  s.Delete(ctx, "k"),
			"List":    second(s.List(ctx, "")),
			"ListDir": second(s.ListDir(ctx, "")),
		} {
			if err == nil || name == "transport" && !errors.Is(err, errInjected) {
				t.Errorf("%s %s: %v", name, op, err)
			}
		}
	}
}

func second[T any](_ T, err error) error { return err }

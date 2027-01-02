// Package httpstore provides Zarr stores over HTTP: plain HTTP(S) with
// Range requests (read-only), and S3-compatible object stores (AWS S3,
// Cloudflare R2, MinIO, GCS interoperability, ...) with SigV4 signing.
//
// They live outside the zarr package so that programs that do not need
// them, such as WebAssembly builds using other HTTP clients, do not link
// net/http.
package httpstore

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"

	zarr "github.com/solomonsealed/zarr-go"
)

var _ zarr.Store = (*HTTP)(nil)

// HTTP reads a Zarr hierarchy over HTTP(S), with Range requests for
// partial reads, or, from NewObject, one object at exactly its URL. It
// cannot list keys, so groups need consolidated metadata to enumerate
// their members. Its errors leave out the URL's user info and the values
// of its query.
type HTTP struct {
	base   *url.URL // without a fragment
	client *http.Client
	// Header is added to every request (e.g. Authorization). Set it before
	// the store is in use: requests read it without a lock.
	Header http.Header
	// MaxIgnoredRange bounds what Get reads when a server ignores Range and
	// answers a ranged request with the whole value (a 200). Get reads the
	// body only up to the end of the range, and no further than
	// MaxIgnoredRange bytes, so a range ending past that, or a suffix or an
	// open-ended range of a longer value, is an error. Zero means
	// DefaultMaxIgnoredRange, and a negative value no limit. Reads of
	// whole values are not limited.
	MaxIgnoredRange int64

	// For a store from NewObject: the object's URL, and the key it
	// answers to.
	object, key string
}

// New returns a store reading keys below baseURL. Each key goes into the
// URL's path, escaped segment by segment, and the URL's query, which may
// name a version or hold a signature, is sent with every request.
//
// A nil client means http.DefaultClient, which keeps up to 100 idle
// connections to a host here, not 2, since a read has many requests in
// progress. If the program has given it a transport, or has replaced
// http.DefaultTransport, that one is used as it is.
func New(baseURL string, client *http.Client) (*HTTP, error) {
	u, err := url.Parse(baseURL)
	if err != nil {
		return nil, err
	}
	if u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
		return nil, fmt.Errorf("httpstore: needs an http(s) URL, not %q", baseURL)
	}
	if client == nil {
		client = http.DefaultClient
	}
	u.Fragment, u.RawFragment = "", ""
	return &HTTP{base: u, client: client, Header: http.Header{}}, nil
}

func (s *HTTP) url(key string) string {
	parts := strings.Split(key, "/")
	for i, p := range parts {
		parts[i] = url.PathEscape(p)
	}
	u := *s.base
	u.RawPath = strings.TrimSuffix(u.EscapedPath(), "/") + "/" + strings.Join(parts, "/")
	u.Path, _ = url.PathUnescape(u.RawPath) // valid: every part is escaped
	return u.String()
}

func (s *HTTP) Get(ctx context.Context, key string, r zarr.ByteRange) ([]byte, bool, error) {
	u := s.object
	if u == "" {
		u = s.url(key)
	} else if key != s.key {
		return nil, false, nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, false, err
	}
	shown := redact(req.URL) // in errors
	for k, v := range s.Header {
		req.Header[k] = v
	}
	switch {
	case r.IsFull():
	case r.Offset < 0:
		req.Header.Set("Range", fmt.Sprintf("bytes=%d", r.Offset))
	case r.Length == 0:
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", r.Offset))
	default:
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", r.Offset, r.Offset+r.Length-1))
	}
	resp, err := do(s.client, req)
	if err != nil {
		if ue, ok := errors.AsType[*url.Error](err); ok {
			ue.URL = shown
		}
		return nil, false, err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusNotFound, http.StatusGone:
		io.Copy(io.Discard, resp.Body)
		return nil, false, nil
	case http.StatusOK:
		if r.IsFull() {
			data, err := io.ReadAll(resp.Body)
			if err != nil {
				return nil, true, err
			}
			reportValue(ctx, resp.Header, int64(len(data)))
			return data, true, nil
		}
		// The server ignored the range and is sending the whole value.
		limit := s.MaxIgnoredRange
		if limit == 0 {
			limit = DefaultMaxIgnoredRange
		}
		b, err := readIgnoredRange(resp.Body, r, limit)
		if err != nil {
			return nil, true, err
		}
		reportValue(ctx, resp.Header, max(resp.ContentLength, 0))
		return b, true, nil
	case http.StatusPartialContent:
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, true, err
		}
		if err := checkRange(r, resp.Header.Get("Content-Range"), len(data)); err != nil {
			return nil, true, fmt.Errorf("httpstore: GET %s: %w", shown, err)
		}
		reportValue(ctx, resp.Header, sizeOf(resp.Header))
		return data, true, nil
	case http.StatusRequestedRangeNotSatisfiable:
		io.Copy(io.Discard, io.LimitReader(resp.Body, 512))
		data, err := notSatisfiable(r, resp.Header.Get("Content-Range"))
		if err != nil {
			return nil, true, fmt.Errorf("httpstore: GET %s: %w", shown, err)
		}
		return data, true, nil
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return nil, false, &HTTPError{URL: shown, Status: resp.StatusCode, Body: string(bytes.TrimSpace(body))}
}

// netTransport is net/http's own default transport.
var netTransport, _ = http.DefaultTransport.(*http.Transport)

// pooledTransport returns a copy of netTransport, one for all stores, that
// keeps the connections of concurrent requests to a host. Over HTTP/1.1 each
// request in progress has its own, and netTransport closes all but 2 of them
// when they become idle. Its limit for all hosts together, 100, stays.
var pooledTransport = sync.OnceValue(func() *http.Transport {
	t := netTransport.Clone()
	t.MaxIdleConnsPerHost = 100
	return t
})

// do sends req with client. http.DefaultClient uses pooledTransport, unless
// the program has set a transport or a limit for idle connections to a host.
func do(client *http.Client, req *http.Request) (*http.Response, error) {
	if client == http.DefaultClient && client.Transport == nil && http.DefaultTransport == netTransport && netTransport.MaxIdleConnsPerHost == 0 {
		c := *client
		c.Transport = pooledTransport()
		client = &c
	}
	return client.Do(req)
}

// reportValue tells the array that reads a value how many bytes it has, and
// which version of it a response is of. A weak ETag can be the same for
// different bytes.
func reportValue(ctx context.Context, h http.Header, size int64) {
	etag := h.Get("ETag")
	if strings.HasPrefix(etag, "W/") {
		etag = ""
	}
	zarr.ReportValue(ctx, zarr.ValueInfo{Version: etag, Size: size})
}

// sizeOf returns the size of the value that a 206 response is a part of, or 0
// if it does not say.
func sizeOf(h http.Header) int64 {
	_, _, size, ok := parseContentRange(h.Get("Content-Range"))
	if !ok {
		return 0
	}
	return max(size, 0)
}

// ignoredRangeError says that a server ignored a range, and the value is too
// long to take the range from it.
type ignoredRangeError struct {
	r     zarr.ByteRange
	limit int64
}

func (e *ignoredRangeError) Error() string {
	return fmt.Sprintf("httpstore: the server ignored the range (%v), and the value is longer than MaxIgnoredRange (%d bytes)", e.r, e.limit)
}

// Is makes it match errors.ErrUnsupported, so that arrays read uncompressed
// chunks whole.
func (e *ignoredRangeError) Is(target error) bool { return target == errors.ErrUnsupported }

// DefaultMaxIgnoredRange is the MaxIgnoredRange of a store that leaves it
// zero.
const DefaultMaxIgnoredRange = 64 << 20

// readIgnoredRange returns r of the value in body, which a server sent
// whole, ignoring Range. It reads the body only up to the end of r, and no
// further than limit bytes (none if negative): a suffix or an open-ended
// range needs the whole value. A range outside the value is read to the
// value's end, so its *zarr.RangeError has the value's size.
func readIgnoredRange(body io.Reader, r zarr.ByteRange, limit int64) ([]byte, error) {
	n := int64(-1) // the bytes to read, or -1 for all
	if r.Offset >= 0 && r.Length > 0 {
		n = r.Offset + r.Length
	}
	if limit >= 0 && limit < math.MaxInt64 && (n < 0 || n > limit) {
		n = limit + 1 // to tell a value of limit bytes from a longer one
	}
	if n >= 0 {
		body = io.LimitReader(body, n)
	}
	data, err := io.ReadAll(body)
	if err != nil {
		return nil, err
	}
	if limit >= 0 && int64(len(data)) > limit {
		return nil, &ignoredRangeError{r, limit}
	}
	return r.Slice(data)
}

// checkRange checks that a 206 response of n bytes with the given
// Content-Range holds exactly r. Servers shorten a range that runs past
// the end of a value to the bytes there are, where other stores refuse
// it: that is a *zarr.RangeError, with the size Content-Range gives.
func checkRange(r zarr.ByteRange, contentRange string, n int) error {
	want := int64(-1) // the length, if r says
	switch {
	case r.Offset < 0:
		want = -r.Offset
	case r.Length > 0:
		want = r.Length
	}
	if contentRange == "" {
		if want >= 0 && int64(n) != want {
			return fmt.Errorf("%d bytes for %v", n, r)
		}
		return nil
	}
	first, last, size, ok := parseContentRange(contentRange)
	if ok && last-first+1 == int64(n) {
		end := size < 0 || last == size-1 // the bytes sent end the value
		short := int64(n) < want && end
		switch {
		case r.Offset < 0:
			if int64(n) == want && end {
				return nil
			}
			if short && first == 0 {
				return &zarr.RangeError{Range: r, Size: size}
			}
		case r.Length > 0:
			if int64(n) == want && first == r.Offset {
				return nil
			}
			if short && first == r.Offset {
				return &zarr.RangeError{Range: r, Size: size}
			}
		default:
			if end && first == r.Offset {
				return nil
			}
		}
	}
	return fmt.Errorf("Content-Range %q with %d bytes for %v", contentRange, n, r)
}

// notSatisfiable reads a 416 response to a request for r, whose
// Content-Range ("bytes */size") may give the value's size: r does not
// lie inside the value, a *zarr.RangeError, unless r starts at its end and
// runs to it. Servers refuse that empty range, which other stores return.
func notSatisfiable(r zarr.ByteRange, contentRange string) ([]byte, error) {
	size := int64(-1)
	if s, ok := strings.CutPrefix(contentRange, "bytes */"); ok {
		if n, err := strconv.ParseInt(s, 10, 64); err == nil && n >= 0 {
			size = n
		}
	}
	if size >= 0 && r.Offset == size && r.Length == 0 {
		return []byte{}, nil
	}
	return nil, &zarr.RangeError{Range: r, Size: size}
}

// parseContentRange parses "bytes first-last/size", where size may be
// "*" (returned as -1).
func parseContentRange(s string) (first, last, size int64, ok bool) {
	spec, ok := strings.CutPrefix(s, "bytes ")
	rng, total, ok2 := strings.Cut(spec, "/")
	a, b, ok3 := strings.Cut(rng, "-")
	if !ok || !ok2 || !ok3 {
		return 0, 0, 0, false
	}
	var err1, err2, err3 error
	first, err1 = strconv.ParseInt(a, 10, 64)
	last, err2 = strconv.ParseInt(b, 10, 64)
	size = -1
	if total != "*" {
		size, err3 = strconv.ParseInt(total, 10, 64)
	}
	return first, last, size, err1 == nil && err2 == nil && err3 == nil && first >= 0 && first <= last
}

// HTTPError is an unexpected HTTP response.
type HTTPError struct {
	URL    string // without its user info or the values of its query
	Status int
	Body   string
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("httpstore: GET %s: HTTP %d %s", e.URL, e.Status, e.Body)
}

package httpstore

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"

	zarr "github.com/solomonsealed/zarr-go"
)

// S3 sends about 100 MB/s over a connection, however fast the network is. So
// a large value is read in parts, over several connections at a time.
const (
	partSize    = 16 << 20
	partsAtOnce = 16      // for all calls of a store, beside their first requests
	maxInParts  = 1 << 30 // no larger buffer is made because a server says so
)

// errParts means that a value could not be read in parts.
var errParts = errors.New("httpstore: cannot be read in parts")

// readValue returns the value of key, all of which resp sends. While it reads
// the start of a large one from resp, it asks for the other parts, from the
// last on, and closes resp where the two meet. This needs one buffer of the
// value's size, and a server that offers ranges and says which version of the
// value it sends, as all parts have to be of the same one.
//
// If a part cannot be had, for example because the value has been replaced,
// the error is errParts. The caller then asks once more and passes no slots:
// everything is read from resp.
func (s *S3) readValue(ctx context.Context, key string, resp *http.Response, slots chan struct{}) ([]byte, error) {
	size, etag := resp.ContentLength, resp.Header.Get("ETag")
	if slots == nil || size < 2*s.partSize || size > maxInParts ||
		!strings.EqualFold(resp.Header.Get("Accept-Ranges"), "bytes") ||
		!strings.HasPrefix(etag, `"`) || // a weak one starts with W/
		resp.Header.Get("Content-Encoding") != "" || runtime.GOOS == "js" { // fetch may decode the value
		return io.ReadAll(resp.Body)
	}
	data := make([]byte, size)
	part := func(i int) []byte { return data[int64(i)*s.partSize : min(int64(i+1)*s.partSize, size)] }
	n := int((size + s.partSize - 1) / s.partSize)
	taken := make([]atomic.Bool, n)
	var failed atomic.Bool
	take := func(i int) bool { return i >= 0 && i < n && !failed.Load() && taken[i].CompareAndSwap(false, true) }

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var others sync.WaitGroup
	var last atomic.Int64
	last.Store(int64(n))
	for range n - 1 {
		select {
		case slots <- struct{}{}:
		default:
			continue // enough requests are in progress
		}
		others.Go(func() {
			defer func() { <-slots }()
			for i := int(last.Add(-1)); take(i); i = int(last.Add(-1)) {
				if err := s.readPart(ctx, key, etag, int64(i)*s.partSize, part(i)); err != nil {
					failed.Store(true)
					cancel()
				}
			}
		})
	}
	var err error
	for i := 0; err == nil && take(i); i++ {
		_, err = io.ReadFull(resp.Body, part(i))
	}
	if err != nil {
		cancel()
	}
	resp.Body.Close() // a request for a part may be waiting for this connection
	others.Wait()
	switch {
	case err != nil:
		return nil, err
	case failed.Load():
		return nil, errParts
	}
	return data, nil
}

// readPart reads the part of key at off, of the version with the given ETag.
func (s *S3) readPart(ctx context.Context, key, etag string, off int64, part []byte) error {
	r := zarr.ByteRange{Offset: off, Length: int64(len(part))}
	resp, err := s.ask(ctx, key, r, etag)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent || resp.Header.Get("ETag") != etag {
		return fmt.Errorf("status %d, ETag %s", resp.StatusCode, resp.Header.Get("ETag"))
	}
	if err := checkRange(r, resp.Header.Get("Content-Range"), len(part)); err != nil {
		return err
	}
	_, err = io.ReadFull(resp.Body, part)
	return err
}

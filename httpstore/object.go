package httpstore

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// NewObject returns a store for the one object at rawURL, such as a COG or
// a COPC file, and the key it answers to: the last segment of the URL's
// path, unescaped ("tile.tif"). Every read requests exactly rawURL,
// without its fragment: its path escaped as it was given, and its query,
// which may name a version or hold a signature. Any other key is not
// found. A nil client means the same as for New.
func NewObject(rawURL string, client *http.Client) (*HTTP, string, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		if ue, ok := errors.AsType[*url.Error](err); ok {
			err = ue.Err // without the URL, which it quotes whole
		}
		return nil, "", fmt.Errorf("httpstore: invalid URL: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
		return nil, "", fmt.Errorf("httpstore: needs an http(s) URL, not %q", redact(u))
	}
	if client == nil {
		client = http.DefaultClient
	}
	u.Fragment, u.RawFragment = "", ""
	p := u.EscapedPath()
	key, _ := url.PathUnescape(p[strings.LastIndex(p, "/")+1:]) // valid escapes
	return &HTTP{object: u.String(), key: key, client: client, Header: http.Header{}}, key, nil
}

// redact returns u without its user info, its fragment or the values of
// its query, which can be secrets.
func redact(u *url.URL) string {
	r := *u
	r.User = nil
	r.Fragment, r.RawFragment = "", ""
	if r.RawQuery != "" {
		params := strings.Split(r.RawQuery, "&")
		for i, p := range params {
			if name, _, ok := strings.Cut(p, "="); ok {
				params[i] = name + "=…"
			} else {
				params[i] = "…"
			}
		}
		r.RawQuery = strings.Join(params, "&")
	}
	return r.String()
}

package consistency

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// jsonDocs are attribute documents with the spellings zarr-python's JSON
// reading and writing normalizes: numbers, escapes, non-ASCII text,
// duplicate keys and non-finite floats.
var jsonDocs = []string{
	`{"ints": [0, -0, 7, -7, 12345678901234567890123, -9223372036854775809]}`,
	`{"floats": [1.5, 1e5, 1E+5, 1e-5, -0.0, 0.1, 1e400, -1e400, 1e-400, 5e-324, 2.5e-324, 1.7976931348623157e308, 123456789.123456789e-3, 100.0, 1e16, 1e15, 0.0001, 0.00001]}`,
	`{"specials": [NaN, Infinity, -Infinity], "nested": {"n": [NaN]}}`,
	`{"text": "plain \" \\ \/ \b \f \n \r \t \u0000 \u001f \u007f \u0080 é     ￿ 😀", "raw": "é 😀 中文 ` + "\x7f" + `"}`,
	`{"a": 1, "b": 2, "a": 3, "": {"": []}}`,
	`{"empty": {}, "list": [], "deep": [[[[{"x": [null, true, false]}]]]]}`,
	`{   "spaced"  :  [ 1 ,2 ,	3 ]
	}`,
}

// randJSON returns a random JSON value as text, in the spellings jsonDocs
// lists; objects (always at the top) have duplicate keys now and then.
func randJSON(rng *rand.Rand, depth int, object bool) string {
	ws := func() string { return []string{"", "", " ", "\n  ", "\t"}[rng.Intn(5)] }
	kind := rng.Intn(9)
	if object {
		kind = 0
	} else if depth > 3 && kind < 2 {
		kind = 2 + rng.Intn(7)
	}
	switch kind {
	case 0:
		var keys []string
		var b strings.Builder
		b.WriteString("{" + ws())
		for i, n := 0, rng.Intn(5); i < n; i++ {
			if i > 0 {
				b.WriteString("," + ws())
			}
			key := randJSONString(rng)
			if len(keys) > 0 && rng.Intn(6) == 0 {
				key = keys[rng.Intn(len(keys))]
			}
			keys = append(keys, key)
			b.WriteString(key + ws() + ":" + ws() + randJSON(rng, depth+1, false))
		}
		return b.String() + ws() + "}"
	case 1:
		parts := make([]string, rng.Intn(5))
		for i := range parts {
			parts[i] = randJSON(rng, depth+1, false)
		}
		return "[" + ws() + strings.Join(parts, ","+ws()) + ws() + "]"
	case 2, 3:
		return randJSONString(rng)
	case 4:
		switch rng.Intn(4) {
		case 0:
			return strconv.FormatInt(rng.Int63()>>uint(rng.Intn(63)), 10)
		case 1:
			return "-" + strconv.FormatInt(rng.Int63()>>uint(rng.Intn(63)), 10)
		case 2:
			return []string{"0", "-0", "9223372036854775808", "-9223372036854775809", "18446744073709551616", "1" + strings.Repeat("0", 40)}[rng.Intn(6)]
		}
		return strconv.Itoa(rng.Intn(100))
	case 5, 6:
		mant := strconv.FormatInt(rng.Int63()>>uint(rng.Intn(63)), 10)
		s := mant
		if rng.Intn(2) == 0 && len(mant) > 1 {
			p := 1 + rng.Intn(len(mant)-1)
			s = mant[:p] + "." + mant[p:]
		} else if rng.Intn(2) == 0 {
			s += ".0"
		}
		if rng.Intn(2) == 0 || !strings.Contains(s, ".") {
			s += []string{"e", "E"}[rng.Intn(2)] + []string{"", "+", "-"}[rng.Intn(3)] + strconv.Itoa(rng.Intn(330))
		}
		if rng.Intn(3) == 0 {
			s = "-" + s
		}
		return s
	case 7:
		return []string{"NaN", "Infinity", "-Infinity"}[rng.Intn(3)]
	}
	return []string{"true", "false", "null"}[rng.Intn(3)]
}

// randJSONString returns a JSON string of mixed characters, raw or
// escaped (surrogate pairs included), always valid UTF-8. It has no lone
// surrogates: Go reads those as U+FFFD (a limitation in README.md).
func randJSONString(rng *rand.Rand) string {
	chars := []rune{'a', 'Z', '0', ' ', '"', '\\', '/', 0, 0x1f, '\b', '\f', '\n', '\r', '\t', 0x7f, 0x80, 0xe9, 0x2028, 0xfeff, 0xffff, 0x4e2d, 0x1f600, 0x10ffff}
	var b strings.Builder
	b.WriteByte('"')
	for i, n := 0, rng.Intn(8); i < n; i++ {
		r := chars[rng.Intn(len(chars))]
		switch {
		case r == '"' || r == '\\':
			b.WriteString(`\` + string(r))
		case r == '/' && rng.Intn(2) == 0:
			b.WriteString(`\/`)
		case r < 0x20 || rng.Intn(3) == 0:
			if r > 0xffff {
				r -= 0x10000
				fmt.Fprintf(&b, `\u%04x\u%04X`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
			} else {
				fmt.Fprintf(&b, []string{`\u%04x`, `\u%04X`}[rng.Intn(2)], r)
			}
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

// TestAttributeJSON stores attribute documents (jsonDocs and random ones)
// in Zarr v3 and v2 arrays, and checks that Go writes them back as
// zarr-python does: Python's json.loads, then json.dumps with
// zarr-python's arguments. -zarr.seed chooses other random documents.
func TestAttributeJSON(t *testing.T) {
	o := pythonOracle(t)
	ctx := context.Background()
	rng := rand.New(rand.NewSource(seedOf(t.Name()) + *randomSeed))
	docs := append([]string{}, jsonDocs...)
	for len(docs) < 300 {
		docs = append(docs, randJSON(rng, 0, true))
	}
	for i, attrs := range docs {
		for _, format := range []int{3, 2} {
			stored := map[string]string{"zarr.json": strings.Replace(v3Doc(`[1]`, `"int8"`, regular(`[1]`), `0`, `[{"name": "bytes"}]`, ``), `"attributes": {}`, `"attributes": `+attrs, 1)}
			if format == 2 {
				stored = map[string]string{".zarray": v2Doc(`[1]`, `[1]`, `"|i1"`, `0`, ``), ".zattrs": attrs}
			}
			py, gd := t.TempDir(), t.TempDir()
			for _, dir := range []string{py, gd} {
				for name, doc := range stored {
					must(t, os.WriteFile(filepath.Join(dir, name), []byte(doc), 0o644))
				}
			}
			var res struct {
				Documents map[string]string `json:"documents"`
			}
			pyErr := o.call("documents", map[string]any{"store": py, "path": ""}, &res)
			a, goErr := zarr.OpenArray(ctx, zarr.NewLocalStore(gd), "", nil)
			if pyErr != nil || goErr != nil {
				t.Fatalf("doc %d (v%d): python %v; go %v\n%s", i, format, pyErr, goErr, attrs)
			}
			name, goDoc := "zarr.json", []byte(nil)
			if format == 3 {
				goDoc, _ = a.Metadata().Document()
			} else {
				name = ".zattrs"
				goDoc, _ = a.Metadata().AttributesDocument()
			}
			want, _ := base64.StdEncoding.DecodeString(res.Documents[name])
			if !bytes.Equal(want, goDoc) {
				t.Fatalf("doc %d (v%d) written back differently:\n%s\n%s", i, format, attrs, lineDiff(string(want), string(goDoc)))
			}
		}
	}
}

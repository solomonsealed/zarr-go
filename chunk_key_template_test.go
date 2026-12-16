package zarr

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// The examples of the zarr-extensions specification
// (chunk-key-encodings/template/examples.tsv).
var templateExamples = []struct{ template, separator, coords, encoded string }{
	{"c/{*}", "/", "11,22,33", "c/11/22/33"},
	{"{*}", ".", "11,22,33", "11.22.33"},
	{"prefix/{*}", "/", "11,22,33", "prefix/11/22/33"},
	{"{*}.suffix", "_", "11,22,33", "11_22_33.suffix"},
	{"{2}/{0}/{1}", ".", "11,22,33", "33/11/22"},
	{"{-1}/{*}", "/", "11,22,33", "33/11/22"},
	{"{*:04}", "/", "11,22,33", "0011/0022/0033"},
	{"{*:02}", "/", "111,2,33", "111/02/33"},
	{"a{{b{*}}}c", ".", "11,22,33", "a{b11.22.33}c"},
}

func TestTemplateExamples(t *testing.T) {
	for _, ex := range templateExamples {
		var coords []uint64
		for _, c := range strings.Split(ex.coords, ",") {
			var v uint64
			for _, r := range c {
				v = 10*v + uint64(r-'0')
			}
			coords = append(coords, v)
		}
		e := ChunkKeyEncoding{Name: "template", Template: ex.template, Separator: ex.separator}
		if err := e.check(len(coords)); err != nil {
			t.Errorf("%s: %v", ex.template, err)
			continue
		}
		if got := e.Key(coords); got != ex.encoded {
			t.Errorf("%s %v: key %q, want %q", ex.template, coords, got, ex.encoded)
		}
		if got, ok := e.Parse(ex.encoded, len(coords)); !ok || !slices.Equal(got, coords) {
			t.Errorf("%s: parsing %q gave %v %v", ex.template, ex.encoded, got, ok)
		}
	}
	e := ChunkKeyEncoding{Name: "template", Template: "{*:04}", Separator: "/"}
	for _, key := range []string{"011/0022/0033", "0011/0022", "0011/0022/0033/0044", "0011/0022/x"} {
		if c, ok := e.Parse(key, 3); ok {
			t.Errorf("parsed %q as %v", key, c)
		}
	}
}

func TestTemplateValidation(t *testing.T) {
	for _, c := range []struct {
		template, separator string
		ndim                int
	}{
		{"chunks", "", 1},       // no expression
		{"/{0}", "", 1},         // begins with /
		{"a/../{0}", "", 1},     // ..
		{"a//{0}", "", 1},       // //
		{`a\{0}`, "", 1},        // backslash
		{"zarr.json{0}", "", 1}, // zarr.json
		{"{0", "", 1},           // unmatched {
		{"{0}}", "", 1},         // unmatched }
		{"{x}", "", 1},          // not an index
		{"{0:4}", "", 1},        // padding without 0
		{"{0:0}", "", 1},        // padding without width
		{"{-0}", "", 1},         // outside the grammar
		{"{*}/{*}", "/", 2},     // two catch-alls
		{"{0}/{0}", "", 2},      // an index twice
		{"{0}/{-2}", "", 2},     // the same coordinate twice
		{"{*}", "", 2},          // catch-all without a separator
		{"{0}", "", 2},          // a coordinate left out
		{"{0}/{1}", "", 1},      // index past the end
		{"{-2}", "", 1},         // index before the start
		{"{0}/{*}", "/", 1},     // catch-all with nothing left
		{"{*}", ".", 0},         // 0-d: nothing to insert
		{"{0:0999999}", "", 1},  // padding beyond the limit
		{"{99999999999999999999}", "", 1},
	} {
		e := ChunkKeyEncoding{Name: "template", Template: c.template, Separator: c.separator}
		if err := e.check(c.ndim); err == nil {
			t.Errorf("%q (%q) accepted for %d dimensions", c.template, c.separator, c.ndim)
		}
		if err := e.uniqueKeys(c.ndim); err == nil {
			t.Errorf("%q (%q): keys unique for %d dimensions", c.template, c.separator, c.ndim)
		}
		if k := e.Key(make([]uint64, c.ndim)); k != "" {
			t.Errorf("%q: key %q", c.template, k)
		}
	}
}

func TestTemplateArrays(t *testing.T) {
	ctx := context.Background()
	s := NewMemoryStore()
	spec := ArraySpec{Shape: []uint64{4, 6, 5}, ChunkShape: []uint64{2, 3, 5}, DataType: "int16", Compressors: []CodecSpec{},
		ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "t/{-1}/{*:02}.bin", Separator: "_"}}
	a, err := CreateArray(ctx, s, "a", spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	doc, _, _ := s.Get(ctx, "a/zarr.json", ByteRange{})
	if !strings.Contains(string(doc), "\"chunk_key_encoding\": {\n    \"name\": \"template\",\n    \"configuration\": {\n      \"template\": \"t/{-1}/{*:02}.bin\",\n      \"separator\": \"_\"\n    }\n  }") {
		t.Errorf("metadata:\n%s", doc)
	}
	v, _ := FromSlice([]uint64{4, 6, 5}, make([]int16, 120))
	for i := range v.Data {
		v.Data[i] = byte(i)
	}
	if err := a.Set(ctx, v); err != nil {
		t.Fatal(err)
	}
	keys, _ := s.List(ctx, "a/t/")
	want := []string{"a/t/0/00_00.bin", "a/t/0/00_01.bin", "a/t/0/01_00.bin", "a/t/0/01_01.bin"}
	if !slices.Equal(keys, want) {
		t.Errorf("keys %v", keys)
	}
	b, err := OpenArray(ctx, s, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := b.ReadAll(ctx)
	if err != nil || !slices.Equal(got.Data, v.Data) {
		t.Fatalf("read back: %v", err)
	}

	// Templates must suit the array, and Zarr v2 has its own encoding.
	for _, bad := range []ArraySpec{
		{Shape: []uint64{4, 6}, DataType: "int8", ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "{0}"}},
		{Shape: []uint64{4}, DataType: "int8", ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "{*}"}},
		{ZarrFormat: 2, Shape: []uint64{4}, DataType: "<i2", ChunkKeyEncoding: ChunkKeyEncoding{Name: "template", Template: "{0}"}},
	} {
		if _, err := bad.Metadata(); err == nil {
			t.Errorf("accepted %+v", bad.ChunkKeyEncoding)
		}
	}
	doc3 := func(cke string) []byte {
		return []byte(`{"zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "int8", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}, "chunk_key_encoding": ` + cke + `, "fill_value": 0, "codecs": [{"name": "bytes"}]}`)
	}
	for _, cke := range []string{
		`{"name": "template", "configuration": {"template": "{0}", "extra": 1}}`,
		`{"name": "template", "configuration": {"separator": "/"}}`,
		`{"name": "template"}`,
		`{"name": "template", "configuration": {"template": 3}}`,
		`{"name": "template", "configuration": {"format": 3}}`,
		`{"name": "template", "configuration": {"template": "{0}", "format": "{0}"}}`,
	} {
		if _, err := ParseMetadata(doc3(cke)); err == nil {
			t.Errorf("accepted %s", cke)
		}
	}
	if m, err := ParseMetadata(doc3(`{"name": "template", "configuration": {"template": "x{0}", "separator": null}}`)); err != nil || m.ChunkKey([]uint64{3}) != "x3" {
		t.Errorf("null separator: %v", err)
	}
	// zarr-template 0.1 stored the template as "format"; it is read, and
	// written back as "template", as zarr-template 0.2 does.
	legacy, err := ParseMetadata(doc3(`{"name": "template", "configuration": {"format": "y{0}"}}`))
	if err != nil || legacy.ChunkKey([]uint64{3}) != "y3" {
		t.Fatalf("legacy format: %v", err)
	}
	written, err := legacy.Document()
	if err != nil || !strings.Contains(string(written), `"template": "y{0}"`) || strings.Contains(string(written), `"format"`) {
		t.Errorf("legacy format written back as %s (%v)", written, err)
	}
}

// clashArray is a 12 x 12 array with unit chunks whose template gives
// chunks (1, 11) and (11, 1) the key "111", as zarr-python 3.4.2 with
// zarr-template 0.2.0 creates it.
const clashArray = `{"shape": [12, 12], "data_type": "uint8", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1]}}, ` +
	`"chunk_key_encoding": {"name": "template", "configuration": {"template": "{0}{1}"}}, "fill_value": 0, ` +
	`"codecs": [{"name": "bytes"}], "attributes": {}, "zarr_format": 3, "node_type": "array", "storage_transformers": []}`

// Templates that let two chunks share a key are refused for new arrays.
// The rule is checked against a search through coordinates around the
// points where numbers gain a digit (9/10, 99/100, 999/1000): the chunks
// of each accepted template have keys of their own, which parse back to
// them, and each refused template gives two chunks the same key.
func TestTemplateDistinctKeys(t *testing.T) {
	values := []uint64{0, 1, 2, 9, 10, 11, 99, 100, 101, 1000, 1001}
	cases := []struct {
		template, separator string
		ndim                int
		clash               bool
	}{
		{"{0}{1}", "", 2, true},
		{"{0:02}{1:02}", "", 2, true}, // padding is a minimum width
		{"{0}1{1}", "", 2, true},      // a literal of digits only
		{"{1}0{0}", "", 2, true},
		{"{*}", "0", 2, true}, // a separator of digits only
		{"k{*:03}.bin", "1", 3, true},
		{"{0}{*}", "/", 3, true},
		{"c/{*}{-1}", ".", 3, true},
		{"{0}_{1}", "", 2, false},
		{"{0}1x{1}", "", 2, false}, // a non-digit among digits
		{"{0}x1{1}", "", 2, false},
		{"{0:02}.{1:02}", "", 2, false},
		{"5{0}/{1}5", "", 2, false}, // digits at either end
		{"{*}", "0x", 2, false},
		{"{*}", "0", 1, false},     // the separator is not used
		{"{0}-{*}", "1", 2, false}, // nor here
		{"{0}{{{1}", "", 2, false}, // a literal brace
		{"{0}", "", 1, false},
	}
	for _, ex := range templateExamples {
		cases = append(cases, struct {
			template, separator string
			ndim                int
			clash               bool
		}{ex.template, ex.separator, 3, false})
	}
	for _, c := range cases {
		e := ChunkKeyEncoding{Name: "template", Template: c.template, Separator: c.separator}
		if err := e.check(c.ndim); err != nil {
			t.Errorf("%q (%q): %v", c.template, c.separator, err)
			continue
		}
		err := e.uniqueKeys(c.ndim)
		if (err != nil) != c.clash {
			t.Errorf("%q (%q) in %d dimensions: got %v, want a clash: %v", c.template, c.separator, c.ndim, err, c.clash)
		}
		_, specErr := ArraySpec{Shape: make([]uint64, c.ndim), DataType: "int8", ChunkKeyEncoding: e}.Metadata()
		if !errors.Is(specErr, err) && (specErr == nil || err == nil || specErr.Error() != err.Error()) {
			t.Errorf("%q (%q): creating gave %v, not %v", c.template, c.separator, specErr, err)
		}
		seen := map[string][]uint64{}
		clashed := ""
		coords := make([]uint64, c.ndim)
		var walk func(d int)
		walk = func(d int) {
			if d == c.ndim {
				k := e.Key(coords)
				if prev, ok := seen[k]; ok && clashed == "" {
					clashed = fmt.Sprintf("%v and %v have the key %q", prev, coords, k)
				}
				seen[k] = slices.Clone(coords)
				if got, ok := e.Parse(k, c.ndim); !c.clash && (!ok || !slices.Equal(got, coords)) {
					t.Errorf("%q (%q): key %q of %v parsed as %v %v", c.template, c.separator, k, coords, got, ok)
				}
				return
			}
			for _, v := range values {
				coords[d] = v
				walk(d + 1)
			}
		}
		walk(0)
		switch {
		case c.clash && clashed == "":
			t.Errorf("%q (%q): refused, but no chunks share a key", c.template, c.separator)
		case !c.clash && clashed != "":
			t.Errorf("%q (%q): accepted, but %s", c.template, c.separator, clashed)
		}
	}
}

// An array stored with such a template opens and reads as zarr-python
// reads it (both chunks read the value last written to their shared key),
// but writing, appending and resizing are refused. Chunk sources that
// address chunks by coordinates, not by key, can still write it.
func TestTemplateClashReadOnly(t *testing.T) {
	ctx := context.Background()
	s := storeOf(map[string]string{"k/zarr.json": clashArray, "k/111": "\x09"})
	before := (&faultStore{MemoryStore: s}).snapshot()
	a, err := OpenArray(ctx, s, "k", nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := a.GetCoordinates(ctx, []int64{1, 11}, []int64{11, 1})
	if err != nil || !slices.Equal(got.Data, []byte{9, 9}) {
		t.Fatalf("read %v, %v", got, err)
	}
	seven, _ := FromSlice([]uint64{}, []uint8{7})
	ones, _ := FromSlice([]uint64{1}, []uint8{1})
	row, _ := FromSlice([]uint64{1, 12}, make([]uint8, 12))
	for name, op := range map[string]func() error{
		"Set":            func() error { return a.Set(ctx, seven, Index(1), Index(11)) },
		"Write":          func() error { return a.Write(ctx, []uint64{0, 0}, row) },
		"SetCoordinates": func() error { return a.SetCoordinates(ctx, ones, []int64{0}, []int64{0}) },
		"Resize":         func() error { return a.Resize(ctx, []uint64{2, 12}) },
		"Resize/grow":    func() error { return a.Resize(ctx, []uint64{13, 12}) },
		"Append":         func() error { return a.Append(ctx, row, 0) },
	} {
		err := op()
		if !errors.Is(err, ErrReadOnly) || !strings.Contains(err.Error(), `chunk key template "{0}{1}" gives some chunks the same key: nothing but digits separates {0} from {1}`) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if after := (&faultStore{MemoryStore: s}).snapshot(); !slices.Equal(a.Shape(), []uint64{12, 12}) || len(diffKeys(after, before)) > 0 {
		t.Fatalf("shape %v, store changed: %v", a.Shape(), diffKeys(after, before))
	}
	// Attributes do not involve chunk keys.
	if err := a.SetAttributes(ctx, map[string]any{"x": 1}); err != nil {
		t.Fatal(err)
	}
	b, err := NewArray([]byte(clashArray), &mapChunks{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Set(ctx, seven, Index(1), Index(11)); err != nil {
		t.Fatal(err)
	}
	if got, err := b.GetCoordinates(ctx, []int64{1, 11}, []int64{11, 1}); err != nil || !slices.Equal(got.Data, []byte{7, 0}) {
		t.Fatalf("read %v, %v", got, err)
	}
}

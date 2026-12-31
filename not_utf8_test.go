package zarr

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// Text that is not UTF-8 is refused before anything is stored. It was stored
// with U+FFFD in place of the bytes, without an error, and a group opened from
// consolidated metadata looked for its nodes under paths changed that way
// (#168). zarr-python 3.4.1 raises a TypeError for bytes, too.
func TestNotUTF8Refused(t *testing.T) {
	ctx := context.Background()
	const bad = "caf\xe9" // ISO 8859-1
	type note struct{ Text any }
	array := func(change func(*ArraySpec)) func(WritableStore, int) error {
		return func(st WritableStore, format int) error {
			spec := ArraySpec{ZarrFormat: format, Shape: []uint64{2}, Type: MustDataType("uint8")}
			change(&spec)
			_, err := CreateArray(ctx, st, "g/a", spec, nil)
			return err
		}
	}
	attribute := func(v any) func(WritableStore, int) error {
		return array(func(s *ArraySpec) { s.Attributes = map[string]any{"title": v} })
	}
	labels := map[string]any{"labels": []string{bad}, "dtype": "<U4", "astype": "|u1"}
	for name, store := range map[string]func(WritableStore, int) error{
		"attribute":                  attribute(bad),
		"attribute name":             array(func(s *ArraySpec) { s.Attributes = map[string]any{bad: 1} }),
		"attribute in a map":         attribute([]any{map[string]any{"x": bad}}),
		"attribute name in a map":    attribute(map[string]string{bad: ""}),
		"attribute in a []string":    attribute([]string{"", bad}),
		"attribute in a struct":      attribute(note{[]*note{{map[string]string{"x": bad}}}}),
		"attribute name in a struct": attribute(note{map[string]int{bad: 1}}),
		"raw attribute":              attribute(json.RawMessage(`["` + bad + `"]`)),
		"raw attribute in a struct":  attribute(note{json.RawMessage(`["` + bad + `"]`)}),
		"fill value":                 array(func(s *ArraySpec) { s.Type, s.FillValue = MustDataType("string"), bad }),
		"fixed-length fill value":    array(func(s *ArraySpec) { s.Type, s.FillValue = FixedLengthUTF32(4), bad }),
		"raw fill value":             array(func(s *ArraySpec) { s.Type, s.FillValue = FixedLengthUTF32(4), json.RawMessage(`"`+bad+`"`) }),
		"struct field":               array(func(s *ArraySpec) { s.Type = Struct(StructField{Name: bad, Type: MustDataType("int8")}) }),
		"codec": array(func(s *ArraySpec) {
			s.Type, s.Filters = FixedLengthUTF32(4), []CodecSpec{Codec(map[int]string{2: "categorize", 3: "numcodecs.categorize"}[s.ZarrFormat], labels)}
		}),
		"dimension name": array(func(s *ArraySpec) { s.ZarrFormat, s.DimensionNames = 3, []string{bad} }),
		"codec in a shard": array(func(s *ArraySpec) {
			s.ZarrFormat, s.Codecs = 3, []CodecSpec{Sharding([]uint64{1}, []CodecSpec{BytesLE(), Codec("gzip", map[string]any{"level": 1, "note": bad})}, nil, "")}
		}),
		"chunk key template": array(func(s *ArraySpec) {
			s.ZarrFormat, s.ChunkKeyEncoding = 3, ChunkKeyEncoding{Name: "template", Template: bad + "/{0}"}
		}),
		"group attribute": func(st WritableStore, format int) error {
			_, err := CreateGroup(ctx, st, "g/a", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"title": bad}}, nil)
			return err
		},
	} {
		for _, format := range []int{2, 3} {
			t.Run(fmt.Sprintf("%s v%d", name, format), func(t *testing.T) {
				st := NewMemoryStore()
				err := store(st, format)
				if !errors.Is(err, ErrNotUTF8) || !strings.Contains(err.Error(), `caf\xe9`) {
					t.Errorf("error %v, want ErrNotUTF8 with the text", err)
				}
				if keys, _ := st.List(ctx, ""); len(keys) != 0 {
					t.Errorf("stored %q", keys)
				}
			})
		}
	}
	for _, dt := range []DataType{MustDataType("string"), FixedLengthUTF32(4)} {
		if _, err := FromValues([]uint64{1}, dt, []string{bad}); !errors.Is(err, ErrNotUTF8) {
			t.Errorf("%s element: %v", dt.Name, err)
		}
	}

	// Existing nodes stay as they are.
	for _, format := range []int{2, 3} {
		st := NewMemoryStore()
		g, err := CreateGroup(ctx, st, "g", GroupSpec{ZarrFormat: format, Attributes: map[string]any{"title": "x"}}, nil)
		must(t, err)
		a, err := CreateArray(ctx, st, "g/"+bad, ArraySpec{ZarrFormat: format, Shape: []uint64{2}, Type: MustDataType("uint8")}, nil)
		must(t, err)
		contents := func() map[string]string {
			out := map[string]string{}
			keys, _ := st.List(ctx, "")
			for _, k := range keys {
				v, _, _ := st.Get(ctx, k, ByteRange{})
				out[k] = string(v)
			}
			return out
		}
		before := contents()
		_, err = ConsolidateMetadata(ctx, st, "g")
		for name, err := range map[string]error{
			"ConsolidateMetadata":     err,
			"SetAttributes of arrays": a.SetAttributes(ctx, map[string]any{"title": bad}),
			"SetAttributes of groups": g.SetAttributes(ctx, map[string]any{"title": bad}),
		} {
			if !errors.Is(err, ErrNotUTF8) {
				t.Errorf("v%d %s: %v", format, name, err)
			}
		}
		if after := contents(); !reflect.DeepEqual(after, before) {
			t.Errorf("v%d: the store changed from %q to %q", format, before, after)
		}
	}
}

// Text that is UTF-8 is kept, U+FFFD itself and what looks like its escape
// included.
func TestUTF8Kept(t *testing.T) {
	ctx := context.Background()
	for _, s := range []string{"", "\ufffd", `\ufffd`, "x\x00y", "line\nbreak \"quoted\"", "\U0001f600", "\uffff", "h\u00f6he"} {
		quoted, err := json.Marshal(s)
		must(t, err)
		escaped := json.RawMessage(strings.ReplaceAll(string(quoted), "\ufffd", `\ufffd`))
		attrs := map[string]any{"plain": s, "slice": []string{s}, "struct": struct{ Text, Raw any }{s, escaped}, "raw": escaped, "name" + s: 1}
		want, err := json.Marshal(map[string]any{"plain": s, "slice": []any{s}, "struct": map[string]any{"Text": s, "Raw": s}, "raw": s, "name" + s: 1})
		must(t, err)
		for _, format := range []int{2, 3} {
			st := NewMemoryStore()
			spec := ArraySpec{ZarrFormat: format, Shape: []uint64{1}, Type: MustDataType("string"), FillValue: s, Attributes: attrs}
			if format == 3 {
				spec.DimensionNames = []string{"d" + s}
			}
			_, err := CreateArray(ctx, st, "g/a"+strings.ReplaceAll(s, "\x00", ""), spec, nil)
			must(t, err)
			g, err := ConsolidateMetadata(ctx, st, "g")
			must(t, err)
			members, err := g.Members(ctx)
			must(t, err)
			a := members[0].(*Array)
			if got, err := json.Marshal(a.Attributes()); err != nil || string(got) != string(want) {
				t.Errorf("v%d %q: attributes %s, %v, want %s", format, s, got, err, want)
			}
			if v, err := a.ReadAll(ctx); err != nil || v.Strings[0] != s {
				t.Errorf("v%d %q: fill value %q, %v", format, s, v.Strings, err)
			}
			if format == 3 && *a.Metadata().DimensionNames[0] != "d"+s {
				t.Errorf("%q: dimension name %q", s, *a.Metadata().DimensionNames[0])
			}
		}
	}
}

// Documents of other programs that hold bytes that are not UTF-8 open, and can
// be written back, with U+FFFD in place of each byte. zarr-python cannot read
// them.
func TestDocumentsNotUTF8(t *testing.T) {
	ctx := context.Background()
	const bad, read = "caf\xe9\xe8", "caf\ufffd\ufffd"
	v2 := `{"shape": [2], "chunks": [2], "dtype": "<U5", "fill_value": "` + bad + `", "order": "C", "filters": [{"id": "shuffle", "elementsize": 4, "note": "` + bad + `"}], "compressor": null, "zarr_format": 2, "note": "` + bad + `"}`
	v3 := `{"shape": [2], "data_type": "string", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}, "chunk_key_encoding": {"name": "template", "configuration": {"template": "` + bad + `/{0}"}}, "fill_value": "` + bad + `", "codecs": [{"name": "vlen-utf8"}, {"name": "gzip", "configuration": {"level": 1, "note": "` + bad + `"}}], "attributes": {"title": "` + bad + `", "` + bad + `": 1}, "dimension_names": ["` + bad + `"], "zarr_format": 3, "node_type": "array", "storage_transformers": [], "x": {"must_understand": false, "note": "` + bad + `"}}`
	attrs := `{"title": "` + bad + `", "` + bad + `": 1}`
	for name, docs := range map[string]map[string]string{
		"v2": {".zgroup": `{"zarr_format": 2}`, ".zattrs": attrs, "a/.zarray": v2, "a/.zattrs": attrs},
		"v3": {"zarr.json": `{"zarr_format": 3, "node_type": "group", "attributes": ` + attrs + `}`, "a/zarr.json": v3},
	} {
		t.Run(name, func(t *testing.T) {
			st := NewMemoryStore()
			for k, v := range docs {
				must(t, st.Set(ctx, k, []byte(v)))
			}
			check := func(n Node) {
				t.Helper()
				if n.Attributes()["title"] != read || n.Attributes()[read] == nil {
					t.Errorf("attributes %q", n.Attributes())
				}
				a, ok := n.(*Array)
				if !ok {
					return
				}
				v, err := a.ReadAll(ctx)
				must(t, err)
				if vals, _ := v.Values(); vals.([]string)[0] != read {
					t.Errorf("fill value %q", vals)
				}
			}
			a, err := OpenArray(ctx, st, "a", nil)
			must(t, err)
			check(a)
			must(t, a.Resize(ctx, []uint64{3}))
			g, err := OpenGroup(ctx, st, "", nil)
			must(t, err)
			check(g)
			g, err = ConsolidateMetadata(ctx, st, "")
			must(t, err)
			members, err := g.Members(ctx)
			must(t, err)
			check(members[0])
			if a, err = OpenArray(ctx, st, "a", nil); err != nil {
				t.Fatal(err)
			}
			check(a)
		})
	}
}

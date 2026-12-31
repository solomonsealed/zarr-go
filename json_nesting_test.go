package zarr

import (
	"errors"
	"reflect"
	"strings"
	"testing"
)

// A document nested deeper than encoding/json reads is refused with an error
// callers can test for, whichever parser sees it first. Before Go 1.27, a
// .zarray of two million brackets overflowed the stack, which ends the
// program (#130).
func TestMetadataNesting(t *testing.T) {
	ctx := t.Context()
	// open reads a node from a store that holds the given documents.
	open := func(docs map[string]string) error {
		s := NewMemoryStore()
		for key, doc := range docs {
			if err := s.Set(ctx, key, []byte(doc)); err != nil {
				t.Fatal(err)
			}
		}
		_, err := Open(ctx, s, "", nil)
		return err
	}
	zarray := v2ArrayDoc("[4]", "[4]")
	with := func(doc, key, value string) string { return `{"` + key + `": ` + value + `, ` + doc[1:] }
	zarrJSON := strings.Replace(v3ArrayDoc("[4]", regularGridJSON("[4]"), `[{"name": "bytes", "configuration": {"endian": "little"}}]`), `"attributes": {}`, `"attributes": {"a": @}`, 1)
	for _, c := range []struct {
		name  string
		above int // levels around the value
		read  func(value string) error
	}{
		{"ParseMetadataV2 .zarray", 1, func(v string) error { _, err := ParseMetadataV2([]byte(with(zarray, "x", v)), nil); return err }},
		{"ParseMetadataV2 .zattrs", 1, func(v string) error {
			_, err := ParseMetadataV2([]byte(zarray), []byte(`{"a": `+v+`}`))
			return err
		}},
		{"ParseMetadata .zarray", 1, func(v string) error { _, err := ParseMetadata([]byte(with(zarray, "x", v))); return err }},
		{"ParseMetadata zarr.json", 2, func(v string) error {
			_, err := ParseMetadata([]byte(strings.Replace(zarrJSON, "@", v, 1)))
			return err
		}},
		{"Open .zarray", 1, func(v string) error { return open(map[string]string{".zarray": with(zarray, "x", v)}) }},
		{"Open .zattrs", 1, func(v string) error { return open(map[string]string{".zarray": zarray, ".zattrs": `{"a": ` + v + `}`}) }},
		{"Open zarr.json", 2, func(v string) error {
			return open(map[string]string{"zarr.json": strings.Replace(zarrJSON, "@", v, 1)})
		}},
		{"Open group zarr.json", 2, func(v string) error {
			return open(map[string]string{"zarr.json": `{"zarr_format": 3, "node_type": "group", "attributes": {"a": ` + v + `}}`})
		}},
		{"Open group .zattrs", 1, func(v string) error {
			return open(map[string]string{".zgroup": `{"zarr_format": 2}`, ".zattrs": `{"a": ` + v + `}`})
		}},
		{"Open group .zmetadata", 3, func(v string) error {
			return open(map[string]string{".zgroup": `{"zarr_format": 2}`, ".zmetadata": `{"metadata": {".zattrs": {"a": ` + v + `}}}`})
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			nested := func(levels int, inner string) string {
				return strings.Repeat("[", levels) + inner + strings.Repeat("]", levels)
			}
			deepest := maxNesting - c.above
			// Brackets in strings are none, and NaN takes a second try.
			for _, inner := range []string{"", `"[[[\"{{{\\"`, "NaN"} {
				if err := c.read(nested(deepest, inner)); err != nil {
					t.Errorf("%d levels around %s: %v", maxNesting, inner, err)
				}
				if err := c.read(nested(deepest+1, inner)); !errors.Is(err, ErrUnsupported) {
					t.Errorf("%d levels around %s: %v, want ErrUnsupported", maxNesting+1, inner, err)
				}
			}
			for _, open := range []string{"[", `{"a":`} {
				if err := c.read(strings.Repeat(open, 3_000_000)); !errors.Is(err, ErrUnsupported) {
					t.Errorf("3 million times %s: %v, want ErrUnsupported", open, err)
				}
			}
		})
	}
}

// Structs nested in structs take memory in proportion to the document. Each
// level used to decode everything below it again and, in Zarr v3, to keep it
// as DataType.Configuration: 92 kB with 1,200 levels held 742 MB (#173).
func TestNestedStructsMemory(t *testing.T) {
	const depth, field = 1200, `{"name": "struct", "configuration": {"fields": [{"name": "a", "data_type": `
	for name, doc := range map[string]string{
		"v3": `{"shape": [1], "data_type": ` + strings.Repeat(field, depth) + `"int8"` + strings.Repeat(`}]}}`, depth) +
			`, "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}}, "chunk_key_encoding": {"name": "default"}, "fill_value": null, "codecs": [{"name": "bytes"}], "zarr_format": 3, "node_type": "array"}`,
		"v2": `{"shape": [1], "chunks": [1], "dtype": ` + strings.Repeat(`[["a", `, depth) + `"|i1"` + strings.Repeat(`]]`, depth) +
			`, "fill_value": null, "order": "C", "filters": null, "compressor": null, "zarr_format": 2}`,
	} {
		var m *Metadata
		var err error
		n := allocated(func() {
			if name == "v3" {
				m, err = ParseMetadata([]byte(doc))
			} else {
				m, err = ParseMetadataV2([]byte(doc), nil)
			}
		})
		must(t, err)
		if most := 250 * uint64(len(doc)); n > most {
			t.Errorf("%s: parsing %d bytes allocated %d kB, more than %d", name, len(doc), n>>10, most>>10)
		}
		levels := 0
		for d := m.DataType; d.Kind == KindStruct; d = d.Fields[0].Type {
			levels++
		}
		if levels != depth || m.DataType.Size != 1 {
			t.Errorf("%s: %d levels of %d bytes", name, levels, m.DataType.Size)
		}
	}

	// Nested types still have their own Configuration.
	d, err := ParseDataTypeJSON([]byte(`{"name": "struct", "configuration": {"fields": [["t", {"name": "struct", "configuration": {"fields": [
		{"name": "x", "data_type": {"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 10}}}]}}]]}}`))
	must(t, err)
	inner := d.Fields[0].Type
	if x := inner.Fields[0].Type; x.ScaleFactor != 10 || !reflect.DeepEqual(x.Configuration, map[string]any{"unit": "s", "scale_factor": 10.0}) {
		t.Errorf("the innermost type is %+v", x)
	}
	if fields, _ := inner.Configuration["fields"].([]any); len(fields) != 1 {
		t.Errorf("the inner struct has the configuration %v", inner.Configuration)
	}
}

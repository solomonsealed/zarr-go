package zarr

import (
	"bytes"
	"fmt"
	"testing"
)

func rawTypeDoc(bits int, fill string) []byte {
	return []byte(fmt.Sprintf(`{"zarr_format":3,"node_type":"array","shape":[1],"data_type":"r%d",`+
		`"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},"chunk_key_encoding":{"name":"default"},`+
		`"fill_value":%s,"codecs":[{"name":"bytes"}]}`, bits, fill))
}

// TestRawFillValueIsWrittenAsItsNumbers checks that the fill value of a raw
// type is written as the list of its bytes, as a list of numbers is.
func TestRawFillValueIsWrittenAsItsNumbers(t *testing.T) {
	for _, b := range [][]byte{{}, {0}, {7}, {1, 20, 255, 0}, bytes.Repeat([]byte{0, 9, 99, 100, 255}, 40)} {
		numbers := make([]any, len(b))
		for i, v := range b {
			numbers[i] = int(v)
		}
		for _, indent := range []int{-1, 0, 2} {
			got, err := marshalPython(jsonObject{{"a", jsonObject{{"fill_value", byteList(b)}}}, {"z", 1}}, indent)
			if err != nil {
				t.Fatal(err)
			}
			want, err := marshalPython(jsonObject{{"a", jsonObject{{"fill_value", numbers}}}, {"z", 1}}, indent)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("%d bytes, indent %d: written as %s, want %s", len(b), indent, got, want)
			}
		}
	}
	m, err := ParseMetadata(rawTypeDoc(32, `[1, 20, 255, 0]`))
	if err != nil {
		t.Fatal(err)
	}
	doc, err := m.Document()
	if err != nil {
		t.Fatal(err)
	}
	if want := "\"fill_value\": [\n    1,\n    20,\n    255,\n    0\n  ]"; !bytes.Contains(doc, []byte(want)) {
		t.Errorf("the document has no %q: %s", want, doc)
	}
	back, err := ParseMetadata(doc)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(back.fill.fixed, []byte{1, 20, 255, 0}) {
		t.Errorf("the fill value reads back as % x", back.fill.fixed)
	}
}

// TestBigRawFillValue checks what the fill value of a large raw type
// costs. An element of r8388608 is a megabyte: parsing its metadata takes
// the fill value and little more, where a list of its numbers took sixteen
// times as much.
func TestBigRawFillValue(t *testing.T) {
	const bits = 8 << 20
	size := uint64(bits / 8)
	var m *Metadata
	var err error
	n := allocated(func() { m, err = ParseMetadata(rawTypeDoc(bits, "null")) })
	if err != nil {
		t.Fatal(err)
	}
	if n > 2*size {
		t.Errorf("parsing the metadata of an element of %d bytes allocated %d", size, n)
	}
	doc, err := m.Document()
	if err != nil {
		t.Fatal(err)
	}
	if got := bytes.Count(doc, []byte("\n    0")); got != int(size) {
		t.Errorf("the document lists %d zeros, want %d", got, size)
	}
}

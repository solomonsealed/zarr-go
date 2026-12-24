package zarr

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// TestParseOrderedRepeatedKeys checks that a key an object repeats keeps
// its first place and takes its last value, as a Python dict has it, in
// objects below and above the size from which the parser indexes its keys.
func TestParseOrderedRepeatedKeys(t *testing.T) {
	for _, n := range []int{1, 2, indexedKeys - 1, indexedKeys, indexedKeys + 1, 3 * indexedKeys, 1000} {
		var doc strings.Builder
		var want jsonObject
		add := func(key, value string) {
			if doc.Len() > 0 {
				doc.WriteString(",")
			}
			fmt.Fprintf(&doc, "%q:%s", key, value)
			want.set(key, json.Number(value))
		}
		for i := range n {
			add("k"+strconv.Itoa(i), strconv.Itoa(i))
		}
		for i := 0; i < n; i += 3 {
			add("k"+strconv.Itoa(i), strconv.Itoa(-i-1))
		}
		add("last", "1")
		add("k0", "2")
		add("last", "3")
		got, err := parseOrdered([]byte("{" + doc.String() + "}"))
		if err != nil {
			t.Fatalf("%d keys: %v", n, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%d keys: parsed as %v, want %v", n, got, want)
		}
	}
}

// manyKeys is the .zarray document of an array, with n keys of no meaning.
func manyKeys(n int) []byte {
	var doc strings.Builder
	doc.WriteString(`{"zarr_format":2,"shape":[1],"chunks":[1],"dtype":"|u1","compressor":null,"fill_value":0,"order":"C","filters":null`)
	for i := range n {
		fmt.Fprintf(&doc, `,"k%d":0`, i)
	}
	doc.WriteString("}")
	return []byte(doc.String())
}

// TestParseManyKeys reads a document of many keys, each of which keeps its
// place.
func TestParseManyKeys(t *testing.T) {
	const n = 20_000
	doc := manyKeys(n)
	m, err := ParseMetadataV2(doc, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(m.Shape, []uint64{1}) {
		t.Errorf("shape %v", m.Shape)
	}
	v, err := parseOrdered(doc)
	if err != nil {
		t.Fatal(err)
	}
	obj, _ := v.(jsonObject)
	keys := 0
	for _, member := range obj {
		if member.Key == "k"+strconv.Itoa(keys) {
			keys++
		}
	}
	if keys != n {
		t.Errorf("%d of the %d keys are in order", keys, n)
	}
}

// BenchmarkParseManyKeys parses documents of many keys, as the consolidated
// metadata of a large hierarchy has them. The time is in proportion to the
// document's size: each size parses as many bytes a second.
func BenchmarkParseManyKeys(b *testing.B) {
	for _, n := range []int{5_000, 20_000, 80_000} {
		doc := manyKeys(n)
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			b.SetBytes(int64(len(doc)))
			for b.Loop() {
				if _, err := ParseMetadataV2(doc, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

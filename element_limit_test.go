package zarr

import (
	"bytes"
	"maps"
	"strings"
	"testing"
)

func wantElementLimit(t *testing.T, err error) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), "MaxElementBytes") {
		t.Fatalf("got %v, want MaxElementBytes error", err)
	}
}

func TestMaxElementBytes(t *testing.T) {
	ctx := t.Context()
	v2 := func(dtype string) []byte {
		doc := strings.Replace(v2ArrayDoc("[1]", "[1]"), `"<i2"`, dtype, 1)
		return []byte(strings.Replace(doc, `"fill_value": 0`, `"fill_value": null`, 1))
	}
	for _, c := range []struct {
		name, key string
		doc       []byte
	}{
		{"raw", "zarr.json", rawTypeDoc(64, "null")},
		{"unicode", ".zarray", v2(`"<U2"`)},
		{"structured", ".zarray", v2(`[["a","<i4"],["b","<i4"]]`)},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := ParseMetadata(c.doc)
			if err != nil {
				t.Fatal(err)
			}
			for _, size := range []int{0, 8} {
				if _, err := ParseMetadataWithOptions(c.doc, &Options{MaxElementBytes: size}); err != nil {
					t.Fatal(err)
				}
			}
			opts := &Options{MaxElementBytes: 7}
			_, err = ParseMetadataWithOptions(c.doc, opts)
			wantElementLimit(t, err)
			if c.key == ".zarray" {
				_, err = ParseMetadataV2WithOptions(c.doc, []byte(`{}`), opts)
				wantElementLimit(t, err)
			}
			_, err = NewArray(c.doc, &fuzzChunks{}, opts)
			wantElementLimit(t, err)
			_, err = NewArrayFromMetadata(m, &fuzzChunks{}, opts)
			wantElementLimit(t, err)
			s := NewMemoryStore()
			if err := s.Set(ctx, c.key, c.doc); err != nil {
				t.Fatal(err)
			}
			_, err = OpenArray(ctx, s, "", opts)
			wantElementLimit(t, err)
		})
	}
}

// Reject large types before allocating a fill value or swap table (#101).
func TestMaxElementBytesBeforeFill(t *testing.T) {
	// Checking the byte order of a Unicode field in a v2 record used to
	// allocate a swap table before the width of the record was known.
	record := strings.Replace(v2ArrayDoc("[1]", "[1]"), `"<i2"`, `[["s",">U65536"]]`, 1)
	for _, doc := range [][]byte{rawTypeDoc(8<<20, "null"), []byte(record)} {
		var err error
		n := allocated(func() { _, err = ParseMetadataWithOptions(doc, &Options{MaxElementBytes: 64 << 10}) })
		wantElementLimit(t, err)
		if n >= 512<<10 {
			t.Fatalf("allocated %d bytes before refusing %s", n, doc)
		}
	}
}

func TestMaxElementBytesBeforeWrite(t *testing.T) {
	ctx := t.Context()
	s := NewMemoryStore()
	if err := s.Set(ctx, "a/.zarray", []byte(v2ArrayDoc("[6]", "[0]"))); err != nil {
		t.Fatal(err)
	}
	opts := Options{MaxElementBytes: 2}
	a, err := OpenArray(ctx, s, "a", &opts)
	if err != nil {
		t.Fatal(err)
	}
	// A pending repair re-reads the store, which could now describe
	// elements too wide for this reader.
	doc := strings.Replace(v2ArrayDoc("[6]", "[1]"), "<i2", "<i8", 1)
	if err := s.Set(ctx, "a/.zarray", []byte(doc)); err != nil {
		t.Fatal(err)
	}
	before := maps.Clone(s.data)
	one, _ := FromSlice([]uint64{1}, []int16{7})
	wantElementLimit(t, a.Set(ctx, one, Index(1)))
	if !maps.EqualFunc(s.data, before, bytes.Equal) {
		t.Fatal("repair changed store")
	}

	spec := ArraySpec{Shape: []uint64{1}, DataType: "int64"}
	_, err = CreateArray(ctx, s, "a", spec, &CreateOptions{Options: opts, Overwrite: true})
	wantElementLimit(t, err)
	if !maps.EqualFunc(s.data, before, bytes.Equal) {
		t.Fatal("overwrite changed store")
	}
}

func TestMaxElementBytesGroupMember(t *testing.T) {
	ctx := t.Context()
	s := NewMemoryStore()
	if _, err := CreateArray(ctx, s, "a", ArraySpec{Shape: []uint64{1}, DataType: "int64"}, nil); err != nil {
		t.Fatal(err)
	}
	for _, consolidated := range []bool{false, true} {
		if consolidated {
			if _, err := ConsolidateMetadata(ctx, s, ""); err != nil {
				t.Fatal(err)
			}
		}
		opts := &Options{MaxElementBytes: 4}
		g, err := OpenGroup(ctx, s, "", opts)
		if err != nil {
			t.Fatal(err)
		}
		// Reusing opts for another open must not relax the group's bound.
		opts.MaxElementBytes = 0
		_, err = g.Member(ctx, "a")
		wantElementLimit(t, err)
	}
}

package zarr

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Fill values

// fillTypes are the data types FuzzFillValue parses fill values for.
var fillTypes = []DataType{
	MustDataType("bool"), MustDataType("int8"), MustDataType("int64"), MustDataType("uint64"),
	MustDataType("int4"), MustDataType("uint2"),
	MustDataType("float16"), MustDataType("float32"), MustDataType("float64"),
	MustDataType("bfloat16"), MustDataType("float8_e4m3fn"), MustDataType("float8_e5m2fnuz"),
	MustDataType("float6_e2m3fn"), MustDataType("float4_e2m1fn"),
	MustDataType("complex64"), MustDataType("complex128"),
	MustDataType("r16"), MustDataType("string"), MustDataType("variable_length_bytes"),
	Datetime64("s", 1), Timedelta64("ms", 10), FixedLengthUTF32(2), NullTerminatedBytes(3), RawBytes(2),
	Struct(StructField{Name: "a", Type: MustDataType("int16")}, StructField{Name: "b", Type: MustDataType("float32")}),
}

// FuzzFillValue parses fill values: one that parses is written back as a
// fill value that parses to the same bits (Zarr v3), or to the same value
// with a float or complex NaN made the canonical one (Zarr v2, which
// writes those as "NaN"; a struct is base64 there, in the byte order of the
// dtype, and keeps its bits).
func FuzzFillValue(f *testing.F) {
	for i := range fillTypes {
		for _, s := range []string{`0`, `-1`, `1.5`, `"NaN"`, `"-Infinity"`, `"0x7fc00001"`, `"0xffff"`, `"NaT"`,
			`[1, "NaN"]`, `[0, 255]`, `"AAE="`, `"ab"`, `true`, `{"a": 1, "b": "Infinity"}`, `null`, `1e400`, `-0.0`} {
			f.Add(uint8(i), []byte(s))
		}
	}
	f.Fuzz(func(t *testing.T, which uint8, raw []byte) {
		d := fillTypes[int(which)%len(fillTypes)]
		fv, err := parseFillValue(raw, d)
		if err != nil {
			return
		}
		for _, format := range []string{"3", "2", "2 (big-endian)"} {
			v2, big := format != "3", format == "2 (big-endian)"
			value, want := fillJSON(d, fv, 3), fv
			if v2 {
				value, want = v2FillJSON(d, fv, big), canonicalNaNs(d, fv)
			}
			doc, err := marshalPython(value, -1)
			if err != nil {
				t.Fatalf("%s %s: writing v%s: %v", d.Name, raw, format, err)
			}
			back, err := parseFillValue(doc, d)
			if v2 {
				back, err = parseV2Fill(doc, d, big)
			}
			if err != nil {
				t.Fatalf("%s %s: written for v%s as %s, which does not parse: %v", d.Name, raw, format, doc, err)
			}
			if !bytes.Equal(back.fixed, want.fixed) || back.str != want.str {
				t.Fatalf("%s %s: written for v%s as %s, which parses as % x %q, not % x %q", d.Name, raw, format, doc, back.fixed, back.str, want.fixed, want.str)
			}
		}
	})
}

// canonicalNaNs returns a float or complex f with each NaN replaced by the
// canonical NaN, as writing it for Zarr v2 as "NaN" does. A struct is left
// as it is, NaN fields included: Zarr v2 writes it as the base64 of its
// bytes, which zarr-python 3.4.1 does too and reads back bit for bit.
func canonicalNaNs(d DataType, f fillValue) fillValue {
	if f.fixed == nil || d.Kind != KindFloat && d.Kind != KindComplex {
		return f
	}
	out := fillValue{fixed: bytes.Clone(f.fixed), str: f.str}
	size := d.componentSize()
	for o := 0; o+size <= len(out.fixed); o += size {
		if isNaNBits(d, getUint(out.fixed[o:], size)) {
			putUint(out.fixed[o:o+size], canonicalNaN(d))
		}
	}
	return out
}

func isNaNBits(d DataType, bits uint64) bool {
	b := make([]byte, d.componentSize())
	putUint(b, bits)
	f := floatAt(d, b)
	return f != f
}

// ---------------------------------------------------------------------------
// Python-compatible JSON

// FuzzPythonJSON reads JSON documents as metadata and attributes are read,
// and writes them back as zarr-python would: the result parses, writing it
// again gives the same bytes, and integers are written as Python writes
// them (TestPythonJSON in consistency compares the output with Python's).
func FuzzPythonJSON(f *testing.F) {
	for _, d := range metadataSeeds() {
		f.Add(d)
	}
	f.Add([]byte(`{"n": NaN, "i": [Infinity, -Infinity], "s": "é😀\u007f\u0000", "x": 1e400, "y": -0.0, "z": 12345678901234567890, "w": -0, "a": 1, "a": 2}`))
	f.Add([]byte(`{"n": [NaN,-Infinity], "s": "\u0000zarr:NaN", "m": 1E+999999990, "t": {"\u0000zarr:Infinity": Infinity}}`))
	f.Fuzz(func(t *testing.T, doc []byte) {
		v, err := parseOrdered(doc)
		if err != nil {
			return
		}
		for _, indent := range []int{-1, 2, 4} {
			out, err := marshalPython(v, indent)
			if err != nil {
				t.Fatalf("%q: writing: %v", doc, err)
			}
			again, err := parseOrdered(out)
			if err != nil {
				t.Fatalf("%q: written as %q, which does not parse: %v", doc, out, err)
			}
			if out2, err := marshalPython(again, indent); err != nil || !bytes.Equal(out, out2) {
				t.Fatalf("%q: written as %q, then as %q (%v)", doc, out, out2, err)
			}
			if bad := nonCanonicalInt(again); bad != "" {
				t.Fatalf("%q: written as %q, with the integer %s (Python writes %s)", doc, out, bad, canonicalInt(bad))
			}
		}
	})
}

// nonCanonicalInt returns an integer of v not written as Python writes
// ints, or "".
func nonCanonicalInt(v any) string {
	switch x := v.(type) {
	case json.Number:
		if s := x.String(); !strings.ContainsAny(s, ".eE") && canonicalInt(s) != s {
			return s
		}
	case []any:
		for _, e := range x {
			if s := nonCanonicalInt(e); s != "" {
				return s
			}
		}
	case jsonObject:
		for _, m := range x {
			if s := nonCanonicalInt(m.Value); s != "" {
				return s
			}
		}
	}
	return ""
}

func canonicalInt(s string) string {
	n, ok := new(big.Int).SetString(s, 10)
	if !ok {
		return "?"
	}
	return n.String()
}

// ---------------------------------------------------------------------------
// Zip archives

func zipSeeds() [][]byte {
	var out [][]byte
	for _, entries := range [][]struct {
		name   string
		method uint16
		data   string
	}{
		{{"zarr.json", zip.Store, `{"zarr_format": 3, "node_type": "group", "attributes": {}}`}, {"a/c/0", zip.Deflate, strings.Repeat("ab", 100)}},
		{{"a/", zip.Store, ""}, {"/a/x", zip.Store, "0123456789"}, {"a/x", zip.Store, "later"}},
		{{"c", zip.Deflate, ""}, {"d", zip.Store, "\x00"}},
	} {
		var buf bytes.Buffer
		w := zip.NewWriter(&buf)
		for _, e := range entries {
			fw, err := w.CreateHeader(&zip.FileHeader{Name: e.name, Method: e.method})
			if err != nil {
				panic(err)
			}
			fw.Write([]byte(e.data))
		}
		if err := w.Close(); err != nil {
			panic(err)
		}
		out = append(out, buf.Bytes())
	}
	return out
}

// FuzzZipStore reads arbitrary bytes as a zip archive. Listing and reading
// every entry, whole and in ranges, fails cleanly or agrees: a range read
// that succeeds gives the bytes of a whole read, or, where a whole read
// fails on what only it checks (the checksum, a data descriptor), the
// bytes stored for the entry, which must all be in the archive. Nothing
// allocates much more than the archive could hold.
func FuzzZipStore(f *testing.F) {
	for _, s := range zipSeeds() {
		f.Add(s, int64(1), int64(3))
	}
	f.Fuzz(func(t *testing.T, data []byte, off, n int64) {
		ctx := context.Background()
		var failure string
		alloc := allocated(func() {
			s, err := NewZipStoreReader(bytes.NewReader(data), int64(len(data)))
			if err != nil {
				return
			}
			keys, _ := s.List(ctx, "")
			s.ListDir(ctx, "")
			for _, k := range keys {
				full, ok, err := s.Get(ctx, k, ByteRange{})
				if !ok && err == nil {
					failure = fmt.Sprintf("%q listed but missing", k)
					return
				}
				// The bytes stored for the entry, if all are in the archive.
				zf := s.files[k]
				var stored []byte
				if rc, rerr := zf.OpenRaw(); rerr == nil && zf.Method == zip.Store {
					if b, rerr := io.ReadAll(rc); rerr == nil && uint64(len(b)) == zf.CompressedSize64 && zf.CompressedSize64 == zf.UncompressedSize64 {
						stored = b
					}
				}
				for _, r := range []ByteRange{{Offset: off, Length: n}, {Offset: -n}, {Offset: off}} {
					part, _, perr := s.Get(ctx, k, r)
					if perr != nil {
						continue
					}
					ref, what := full, "reading it whole"
					if err != nil {
						if stored == nil {
							failure = fmt.Sprintf("%q: %v read as % x, but reading it whole fails (%v), and its stored bytes are not all in the archive", k, r, part, err)
							return
						}
						ref, what = stored, "its stored bytes"
					}
					if want, werr := r.Slice(ref); werr != nil || !bytes.Equal(part, want) {
						failure = fmt.Sprintf("%q: %v read as % x, not % x from %s (%v)", k, r, part, want, what, werr)
						return
					}
				}
			}
		})
		if failure != "" {
			t.Fatal(failure)
		}
		if alloc > 256<<20 {
			t.Fatalf("%d MiB allocated reading %d bytes", alloc>>20, len(data))
		}
	})
}

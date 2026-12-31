package zarr

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

// TestFillValueSpec parses fill values as the v3 spec's "Permitted fill
// values" lists them, and checks how each is written back.
func TestFillValueSpec(t *testing.T) {
	for _, tc := range []struct {
		dt, in string
		bits   string // little-endian bytes in hex; "" if refused
		v3, v2 string // written back; "" for the same as v3, or for v2 not applicable
	}{
		// Floats: a JSON number rounded half to even, the three special
		// strings, or the bit pattern in hex.
		{"float32", `1.5`, "0000c03f", `1.5`, ``},
		{"float32", `0.1`, "cdcccc3d", `0.10000000149011612`, ``},
		{"float16", `2049`, "0068", `2048.0`, ``},
		{"float16", `2051`, "0268", `2052.0`, ``},
		{"float64", `-0.0`, "0000000000000080", `-0.0`, ``},
		{"float32", `"NaN"`, "0000c07f", `"NaN"`, ``},
		{"float64", `"NaN"`, "000000000000f87f", `"NaN"`, ``},
		{"float16", `"NaN"`, "007e", `"NaN"`, ``},
		{"float32", `"Infinity"`, "0000807f", `"Infinity"`, ``},
		{"float64", `"-Infinity"`, "000000000000f0ff", `"-Infinity"`, ``},
		{"float32", `"0x3f800000"`, "0000803f", `1.0`, ``},
		{"float32", `"0x80000000"`, "00000080", `-0.0`, ``},
		{"float32", `"0x7fc00000"`, "0000c07f", `"NaN"`, ``},
		{"float32", `"0x7FC00000"`, "0000c07f", `"NaN"`, ``},
		// A NaN other than "NaN" keeps its bits: only hex can spell it.
		{"float32", `"0x7fc00001"`, "0100c07f", `"0x7fc00001"`, `"NaN"`},
		{"float32", `"0x7FC00001"`, "0100c07f", `"0x7fc00001"`, `"NaN"`},
		{"float32", `"0xffc00000"`, "0000c0ff", `"0xffc00000"`, `"NaN"`},
		{"float32", `"0x7f800001"`, "0100807f", `"0x7f800001"`, `"NaN"`}, // signaling
		{"float16", `"0x7c01"`, "017c", `"0x7c01"`, ``},
		// Sub-byte types: two digits, holding only the element's bits.
		{"float4_e2m1fn", `"0x0f"`, "0f", `-6.0`, ``},
		{"float4_e2m1fn", `"0x10"`, "", ``, ``},
		{"float6_e2m3fn", `"0x40"`, "", ``, ``},
		{"float64", `"0x7ff00000000007a2"`, "a20700000000f07f", `"0x7ff00000000007a2"`, `"NaN"`}, // R's NA
		{"float16", `"0x7e01"`, "017e", `"0x7e01"`, ``},
		{"bfloat16", `"0x7fc1"`, "c17f", `"0x7fc1"`, ``},
		// Two digits per byte, no fewer (zarr-python reads "0x3c00" as a
		// float16 whatever the type) and no more.
		{"float32", `"0x7fc0000"`, "", ``, ``},
		{"float32", `"0x3c00"`, "", ``, ``},
		{"float64", `"0x3f800000"`, "", ``, ``},
		{"float32", `"0x7fc000000"`, "", ``, ``},
		{"float32", `"0x"`, "", ``, ``},
		{"float32", `"0X7FC00000"`, "", ``, ``},
		{"float32", `"0x7fc0000g"`, "", ``, ``},
		{"float32", `" 0x7fc00000"`, "", ``, ``},
		{"float32", `"nan"`, "", ``, ``},
		{"float32", `"1.5"`, "", ``, ``},
		{"float32", `[1]`, "", ``, ``},
		{"float32", `true`, "", ``, ``},
		// Complex: two components, each as for floats.
		{"complex64", `[1, 2]`, "0000803f00000040", `[1.0, 2.0]`, ``},
		{"complex64", `["-Infinity", "NaN"]`, "000080ff0000c07f", `["-Infinity", "NaN"]`, ``},
		{"complex64", `["0x7fc00001", "0x3f800000"]`, "0100c07f0000803f", `["0x7fc00001", 1.0]`, ``},
		{"complex64", `[1]`, "", ``, ``},
		{"complex64", `[1, 2, 3]`, "", ``, ``},
		{"complex64", `1`, "", ``, ``},
		// Integers: JSON numbers in range. Integral floats are accepted,
		// as zarr-python and TensorStore accept them; hex strings are not.
		{"int8", `127`, "7f", `127`, ``},
		{"int8", `-128`, "80", `-128`, ``},
		{"int8", `128`, "", ``, ``},
		{"uint8", `-1`, "", ``, ``},
		{"uint64", `18446744073709551615`, "ffffffffffffffff", `18446744073709551615`, ``},
		{"int64", `-9223372036854775808`, "0000000000000080", `-9223372036854775808`, ``},
		{"uint64", `18446744073709551616`, "", ``, ``},
		{"int64", `9223372036854775808`, "", ``, ``},
		{"int64", `-9223372036854775809`, "", ``, ``},
		{"uint64", `1.8446744073709551615e19`, "ffffffffffffffff", `18446744073709551615`, ``},
		{"int16", `1.0`, "0100", `1`, ``},
		{"int16", `1e2`, "6400", `100`, ``},
		{"int16", `1.5`, "", ``, ``},
		{"int32", `"0x00000001"`, "", ``, ``},
		{"uint8", `"0x01"`, "", ``, ``},
		{"int8", `"NaT"`, "", ``, ``},
		{"int4", `-8`, "08", `-8`, ``}, // stored in the low 4 bits
		{"int4", `8`, "", ``, ``},
		// Booleans.
		{"bool", `true`, "01", `true`, ``},
		{"bool", `false`, "00", `false`, ``},
		{"bool", `"true"`, "", ``, ``},
		// Raw bits: exactly N/8 integers in [0, 255] (or TensorStore's
		// base64), written back as integers.
		{"r16", `[1, 2]`, "0102", `[1, 2]`, ``},
		{"r16", `"AQI="`, "0102", `[1, 2]`, ``},
		{"r8", `[255]`, "ff", `[255]`, ``},
		{"r16", `[1]`, "", ``, ``},
		{"r16", `[1, 2, 3]`, "", ``, ``},
		{"r16", `"AQ=="`, "", ``, ``},
		{"r8", `[256]`, "", ``, ``},
		{"r8", `[-1]`, "", ``, ``},
	} {
		d := MustDataType(tc.dt)
		f, err := parseFillValue(json.RawMessage(tc.in), d)
		if tc.bits == "" {
			if err == nil {
				t.Errorf("%s %s: accepted as % x", tc.dt, tc.in, f.fixed)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s %s: %v", tc.dt, tc.in, err)
			continue
		}
		if got := hex.EncodeToString(f.fixed); got != tc.bits {
			t.Errorf("%s %s: bits %s, want %s", tc.dt, tc.in, got, tc.bits)
		}
		for format, want := range map[int]string{3: tc.v3, 2: tc.v2} {
			if want == "" {
				continue // v2 only where it differs
			}
			b, err := marshalPython(fillJSON(d, f, format), -1)
			if err != nil || string(b) != want {
				t.Errorf("%s %s: v%d writes %s (%v), want %s", tc.dt, tc.in, format, b, err, want)
			}
		}
	}
}

// TestFillValueFarOutOfRange checks that an integer fill value that no type
// holds is refused before it is converted: the conversion builds every
// digit of the number, 40 MiB of them for 1e100000000.
func TestFillValueFarOutOfRange(t *testing.T) {
	pair := Struct(StructField{Name: "a", Type: MustDataType("int16")}, StructField{Name: "b", Type: MustDataType("float32")})
	for _, tc := range []struct {
		dt DataType
		in string
	}{
		{MustDataType("int8"), `1e100000000`},
		{MustDataType("int64"), `-1e100000000`},
		{MustDataType("uint64"), `1e646456990`},
		{MustDataType("uint64"), `1e20`},
		{Datetime64("s", 1), `1e100000000`},
		{Timedelta64("ms", 10), `-1e100000000`},
		{pair, `{"a": 1e100000000, "b": 0}`},
	} {
		for _, parse := range []func(json.RawMessage, DataType) (fillValue, error){parseFillValue, parseV2FillLE} {
			var err error
			n := allocated(func() { _, err = parse(json.RawMessage(tc.in), tc.dt) })
			if err == nil {
				t.Errorf("%s %s: accepted", tc.dt.Name, tc.in)
			}
			if n > 1<<20 {
				t.Errorf("%s %s: refusing it allocated %d KiB", tc.dt.Name, tc.in, n>>10)
			}
		}
	}
}

// parseV2FillLE is parseV2Fill for a little-endian dtype.
func parseV2FillLE(raw json.RawMessage, d DataType) (fillValue, error) {
	return parseV2Fill(raw, d, false)
}

// TestV2FillNoHex checks that Zarr v2 fills take no hex bit patterns
// (zarr-python 3.4.2 refuses them too).
func TestV2FillNoHex(t *testing.T) {
	for _, tc := range []struct {
		dt, in string
		ok     bool
	}{
		{"float32", `"NaN"`, true},
		{"float32", `"0x3f800000"`, false},
		{"complex64", `["NaN", 1.0]`, true},
		{"complex64", `["0x3f800000", 0.0]`, false},
		{"complex64", `[0.0, "0x3f800000"]`, false},
		{"int32", `"0x00000001"`, false},
	} {
		if _, err := parseV2FillLE(json.RawMessage(tc.in), MustDataType(tc.dt)); (err == nil) != tc.ok {
			t.Errorf("%s %s: %v", tc.dt, tc.in, err)
		}
	}
}

// TestNaNFillKept checks that a NaN fill value other than "NaN" survives
// writing the metadata back (zarr-python 3.4.2 writes "NaN" instead), and
// that missing chunks read as it.
func TestNaNFillKept(t *testing.T) {
	ctx := context.Background()
	st := NewMemoryStore()
	doc := `{"zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "float64",
		"chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
		"chunk_key_encoding": {"name": "default"}, "fill_value": "0x7ff00000000007a2",
		"codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "attributes": {}}`
	st.Set(ctx, "a/zarr.json", []byte(doc))
	if _, err := CreateGroup(ctx, st, "", GroupSpec{}, nil); err != nil {
		t.Fatal(err)
	}
	a, err := OpenArray(ctx, st, "a", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.SetAttributes(ctx, map[string]any{"x": 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := ConsolidateMetadata(ctx, st, ""); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"a/zarr.json", "zarr.json"} {
		b, _, _ := st.Get(ctx, key, ByteRange{})
		if !strings.Contains(string(b), `"fill_value": "0x7ff00000000007a2"`) {
			t.Errorf("%s:\n%s", key, b)
		}
	}
	got, err := a.ReadAll(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if want := strings.Repeat("a20700000000f07f", 4); hex.EncodeToString(got.Data) != want {
		t.Errorf("missing chunks read % x", got.Data)
	}
	// Created from Go, math.NaN() (which has a payload) is the plain "NaN".
	b, err := CreateArray(ctx, st, "b", ArraySpec{Shape: []uint64{2}, DataType: "float64", FillValue: "NaN"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	c, err := CreateArray(ctx, st, "c", ArraySpec{Shape: []uint64{2}, DataType: "float64", FillValue: math.NaN()}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, arr := range []*Array{b, c} {
		doc, _ := arr.Metadata().Document()
		if !strings.Contains(string(doc), `"fill_value": "NaN"`) {
			t.Errorf("%s:\n%s", arr.Path(), doc)
		}
	}
}

// TestStructNaNFillKept checks that a struct fill value keeps the bits of
// a NaN field in both formats (#97). Zarr v2 stores the struct as the
// base64 of its bytes, which zarr-python 3.4.1 writes and reads bit for
// bit; a float fill value has only "NaN" there. Zarr v3 stores it field by
// field, the NaN as its bits (zarr-python writes "NaN" for the field).
func TestStructNaNFillKept(t *testing.T) {
	d := Struct(StructField{Name: "a", Type: MustDataType("int16")}, StructField{Name: "b", Type: MustDataType("float32")})
	const bits = "d34d34d3bd7f" // 19923 and the NaN 0x7fbdd334
	for _, tc := range []struct {
		format  int
		in, out string
	}{
		{2, `"0000071/"`, `"0000071/"`},
		{3, `"0000071/"`, `{"a": 19923, "b": "0x7fbdd334"}`},
		{3, `{"a": 19923, "b": "0x7fbdd334"}`, `{"a": 19923, "b": "0x7fbdd334"}`},
	} {
		parse := parseFillValue
		if tc.format == 2 {
			parse = parseV2FillLE
		}
		f, err := parse(json.RawMessage(tc.in), d)
		if err != nil || hex.EncodeToString(f.fixed) != bits {
			t.Errorf("v%d %s: parsed as % x (%v)", tc.format, tc.in, f.fixed, err)
			continue
		}
		if b, err := marshalPython(fillJSON(d, f, tc.format), -1); err != nil || string(b) != tc.out {
			t.Errorf("v%d %s: written as %s (%v), want %s", tc.format, tc.in, b, err, tc.out)
		}
	}

	// The document zarr-python writes for that fill value, and arrays
	// created from Go with it in both formats: missing chunks read as it.
	ctx := context.Background()
	st := NewMemoryStore()
	doc := `{"shape": [3], "chunks": [3], "dtype": [["a", "<i2"], ["b", "<f4"]], "fill_value": "0000071/",
		"order": "C", "filters": null, "dimension_separator": ".", "compressor": null, "zarr_format": 2}`
	st.Set(ctx, "a/.zarray", []byte(doc))
	for format := 2; format <= 3; format++ {
		spec := ArraySpec{ZarrFormat: format, Shape: []uint64{3}, Type: d, FillValue: json.RawMessage(`"0000071/"`)}
		if _, err := CreateArray(ctx, st, fmt.Sprintf("v%d", format), spec, nil); err != nil {
			t.Fatal(err)
		}
	}
	for _, path := range []string{"a", "v2", "v3"} {
		arr, err := OpenArray(ctx, st, path, nil)
		if err != nil {
			t.Fatal(err)
		}
		got, err := arr.ReadAll(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if want := strings.Repeat(bits, 3); hex.EncodeToString(got.Data) != want {
			t.Errorf("%s: missing chunks read % x", path, got.Data)
		}
	}
}

// TestBigEndianStructFill checks that the base64 fill value of a Zarr v2
// struct is read and written in the byte order of its dtype, like an element
// in a chunk (#131). zarr-python 2.18.7 and 3.4.1 wrote the texts and read
// these elements from them. 3.4.1 also reads JSON objects, whose numbers have
// no byte order, and writes them back as text. Go used to take the bytes as
// little-endian.
func TestBigEndianStructFill(t *testing.T) {
	ctx := context.Background()
	const nested = `[["a", ">i2"], ["n", [["x", ">f8"], ["y", ">u2"]]], ["z", ">i8"]]`
	for _, tc := range []struct{ name, dtype, fill, text, elem string }{
		{"numbers", `[["a", ">i4"], ["b", ">f4"]]`, `"AAAAAUAgAAA="`, `AAAAAUAgAAA=`, `map[a:1 b:2.5]`},
		{"little-endian", `[["a", "<i4"], ["b", "<f4"]]`, `"AQAAAAAAIEA="`, `AQAAAAAAIEA=`, `map[a:1 b:2.5]`},
		{"nested", nested, `"AAFABAAAAAAAAAAD//////////w="`, `AAFABAAAAAAAAAAD//////////w=`, `map[a:1 n:map[x:2.5 y:3] z:-4]`},
		{"object", nested, `{"a": 1, "n": {"x": 2.5, "y": 3}, "z": -4}`, `AAFABAAAAAAAAAAD//////////w=`, `map[a:1 n:map[x:2.5 y:3] z:-4]`},
		{"text in an object", nested, `{"a": 1, "n": "QAQAAAAAAAAAAw==", "z": -4}`, `AAFABAAAAAAAAAAD//////////w=`, `map[a:1 n:map[x:2.5 y:3] z:-4]`},
		{"times", `[["t", ">M8[s]"], ["d", ">m8[ms]"], ["i", ">i2"]]`, `"AAAAAF4NXaUAAAAAAAAABQAH"`, `AAAAAF4NXaUAAAAAAAAABQAH`, `map[d:5 i:7 t:1577934245]`},
		{"NaT", `[["t", ">M8[D]"], ["i", ">i4"]]`, `"gAAAAAAAAAAAAAAH"`, `gAAAAAAAAAAAAAAH`, `map[i:7 t:-9223372036854775808]`},
		{"strings", `[["s", "|S3"], ["u", ">U2"], ["i", ">i4"]]`, `"YWIAAAAAeAAAAHkAAAAJ"`, `YWIAAAAAeAAAAHkAAAAJ`, `map[i:9 s:[97 98] u:xy]`},
		{"others", `[["c", ">c8"], ["h", ">f2"], ["b", "|b1"], ["v", "|V3"]]`, `"P4AAAEAAAAA4AAEBAgM="`, `P4AAAEAAAAA4AAEBAgM=`, `map[b:true c:(1+2i) h:0.5 v:[1 2 3]]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := NewMemoryStore()
			must(t, st.Set(ctx, "a/.zarray", []byte(`{"shape": [3], "chunks": [2], "dtype": `+tc.dtype+`, "fill_value": `+tc.fill+
				`, "order": "C", "filters": null, "dimension_separator": ".", "compressor": null, "zarr_format": 2}`)))
			a, err := OpenArray(ctx, st, "a", nil)
			must(t, err)
			read := func(a *Array, n int) *NDArray {
				t.Helper()
				v, err := a.ReadAll(ctx)
				must(t, err)
				vals, err := v.Values()
				must(t, err)
				if want := "[" + strings.TrimSpace(strings.Repeat(tc.elem+" ", n)) + "]"; fmt.Sprint(vals) != want {
					t.Errorf("missing chunks read %v, want %s", vals, want)
				}
				return v
			}
			fill := read(a, 3)

			// A write to a part of a missing chunk stores the fill value in
			// the rest. The whole chunk of fill values is not stored.
			size := a.DataType().Size
			must(t, a.Write(ctx, []uint64{0}, &NDArray{Shape: []uint64{1}, DataType: a.DataType(), Data: make([]byte, size)}))
			chunk, _, _ := st.Get(ctx, "a/0", ByteRange{})
			if want := strings.Repeat("00", size); len(chunk) != 2*size || hex.EncodeToString(chunk[:size]) != want || base64.StdEncoding.EncodeToString(chunk[size:]) != tc.text {
				t.Errorf("stored %x, want zeros and then the bytes of %s", chunk, tc.text)
			}
			must(t, a.Set(ctx, fill))
			if keys, _ := st.List(ctx, "a/"); len(keys) != 1 {
				t.Errorf("chunks of fill values are stored: %v", keys)
			}

			// Resize writes the document anew.
			must(t, a.Resize(ctx, []uint64{4}))
			doc, _, _ := st.Get(ctx, "a/.zarray", ByteRange{})
			if !strings.Contains(string(doc), `"fill_value": "`+tc.text+`"`) {
				t.Errorf("the fill value is not written back as %s: %s", tc.text, doc)
			}
			a, err = OpenArray(ctx, st, "a", nil)
			must(t, err)
			read(a, 4)
		})
	}
}

// Python's json writes non-finite floats bare, and zarr-python 3.4.2 reads
// them in fill values and codec configurations (#41): fill values as the
// strings "NaN", "Infinity" and "-Infinity", which both write back, and
// codec configurations as numbers, which both write back bare.
func TestBareNonFiniteMetadata(t *testing.T) {
	ctx := context.Background()
	bytesLE := `{"name": "bytes", "configuration": {"endian": "little"}}`
	v3 := func(dataType, fill, codecs string) map[string]string {
		return map[string]string{"zarr.json": `{"zarr_format": 3, "node_type": "array", "shape": [2], "data_type": ` + dataType +
			`, "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}, "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": ` +
			fill + `, "codecs": [` + codecs + `], "attributes": {}}`}
	}
	v2 := func(dtype, fill, filters string) map[string]string {
		return map[string]string{".zarray": `{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": ` + dtype + `, "fill_value": ` + fill +
			`, "order": "C", "filters": ` + filters + `, "compressor": null}`}
	}
	scaleOffset := func(cfg string) string { return `{"name": "scale_offset", "configuration": ` + cfg + `}, ` + bytesLE }
	struct2 := `{"name": "struct", "configuration": {"fields": [{"name": "a", "data_type": "int32"}, {"name": "b", "data_type": "float64"}]}}`
	for _, c := range []struct {
		name string
		docs map[string]string
		fill string // the fill value's bytes, in hex
		// written is a part of the document written back after a
		// resize, spaces removed; err the error refusing the array.
		written, err string
	}{
		{"v3 NaN", v3(`"float32"`, `NaN`, bytesLE), "0000c07f", `"fill_value":"NaN"`, ""},
		{"v3 Infinity", v3(`"float64"`, ` Infinity`, bytesLE), "000000000000f07f", `"fill_value":"Infinity"`, ""},
		{"v3 -Infinity", v3(`"float16"`, `-Infinity`, bytesLE), "00fc", `"fill_value":"-Infinity"`, ""},
		{"v3 complex", v3(`"complex64"`, `[NaN, -Infinity]`, bytesLE), "0000c07f000080ff", `"fill_value":["NaN","-Infinity"]`, ""},
		{"v3 struct field", v3(struct2, `{"a": 1, "b": NaN}`, bytesLE), "01000000000000000000f87f", `"fill_value":{"a":1,"b":"NaN"}`, ""},
		{"v3 int32", v3(`"int32"`, `NaN`, bytesLE), "", "", "invalid fill_value NaN for int32"},
		{"v3 int32 Infinity", v3(`"int32"`, `-Infinity`, bytesLE), "", "", "invalid fill_value -Infinity for int32"},
		{"v3 bool", v3(`"bool"`, `Infinity`, bytesLE), "", "", "invalid fill_value Infinity for bool"},
		{"v2 NaN", v2(`"<f8"`, `NaN`, `null`), "000000000000f87f", `"fill_value":"NaN"`, ""},
		{"v2 Infinity", v2(`">f4"`, `Infinity`, `null`), "0000807f", `"fill_value":"Infinity"`, ""},
		{"v2 complex", v2(`"<c16"`, `[NaN, 0.0]`, `null`), "000000000000f87f0000000000000000", `"fill_value":["NaN",0.0]`, ""},
		// zarr-python: "Expected a dict or base64-encoded string".
		{"v2 struct", v2(`[["a", "<i4"], ["b", "<f8"]]`, `NaN`, `null`), "", "", "invalid fill_value NaN for struct"},
		{"v2 int32", v2(`"<i4"`, `NaN`, `null`), "", "", "invalid fill_value NaN for int32"},
		{"scale_offset", v3(`"float64"`, `0.0`, scaleOffset(`{"offset": NaN, "scale": 2}`)), "0000000000000000", `"offset":NaN,"scale":2`, ""},
		{"scale_offset scale", v3(`"float32"`, `0.0`, scaleOffset(`{"offset": 1, "scale": -Infinity}`)), "00000000", `"offset":1,"scale":-Infinity`, ""},
		{"fixedscaleoffset", v3(`"float64"`, `0.0`, `{"name": "numcodecs.fixedscaleoffset", "configuration": {"offset": 0, "scale": Infinity, "dtype": "<f8"}}, `+bytesLE),
			"0000000000000000", `"offset":0,"scale":Infinity`, ""},
		{"cast_value", v3(`"float64"`, `0.0`, `{"name": "cast_value", "configuration": {"data_type": "int8", "out_of_range": "clamp", "scalar_map": {"encode": [[NaN, 0]], "decode": [[0, NaN]]}}}, {"name": "bytes"}`),
			"0000000000000000", `"encode":[[NaN,0]],"decode":[[0,NaN]]`, ""},
		{"inside a shard", v3(`"float64"`, `0.0`, `{"name": "sharding_indexed", "configuration": {"chunk_shape": [1], "codecs": [`+scaleOffset(`{"offset": NaN, "scale": 2}`)+`], "index_codecs": [`+bytesLE+`], "index_location": "end"}}`),
			"0000000000000000", `"offset":NaN,"scale":2`, ""},
		{"v2 fixedscaleoffset", v2(`"<f8"`, `0.0`, `[{"id": "fixedscaleoffset", "offset": NaN, "scale": 10, "dtype": "<f8"}]`),
			"0000000000000000", `{"id":"fixedscaleoffset","scale":10,"offset":NaN,"dtype":"<f8","astype":"<f8"}`, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := NewMemoryStore()
			for name, doc := range c.docs {
				must(t, s.Set(ctx, "a/"+name, []byte(doc)))
			}
			a, err := OpenArray(ctx, s, "a", nil)
			if c.err != "" {
				if err == nil || !strings.Contains(err.Error(), c.err) {
					t.Fatalf("got %v, want an error containing %q", err, c.err)
				}
				return
			}
			must(t, err)
			if got := hex.EncodeToString(a.FillValue().Data); got != c.fill {
				t.Errorf("fill value %s, want %s", got, c.fill)
			}
			if _, err := a.ReadAll(ctx); err != nil {
				t.Fatal(err)
			}
			if a.DataType().Kind == KindFloat {
				// Values pass through the codecs (NaN after them all,
				// here, as in zarr-python).
				must(t, a.Set(ctx, a.FillValue(), Index(0)))
			}
			must(t, a.Resize(ctx, []uint64{3}))
			for name := range c.docs {
				doc, _, _ := s.Get(ctx, "a/"+name, ByteRange{})
				if !strings.Contains(strings.Join(strings.Fields(string(doc)), ""), c.written) {
					t.Errorf("wrote back\n%s\nwithout %s", doc, c.written)
				}
			}
			if _, err := OpenArray(ctx, s, "a", nil); err != nil {
				t.Errorf("reopening: %v", err)
			}
		})
	}

	// NaN in a numcodecs configuration is Python's, without the payload
	// of math.NaN: values encoded with it are stored as zarr-python stores
	// them.
	s := NewMemoryStore()
	must(t, s.Set(ctx, "a/.zarray", []byte(v2(`"<f8"`, `0.0`, `[{"id": "fixedscaleoffset", "offset": NaN, "scale": 10, "dtype": "<f8"}]`)[".zarray"])))
	a, err := OpenArray(ctx, s, "a", nil)
	must(t, err)
	data, _ := FromSlice([]uint64{2}, []float64{1, 2})
	must(t, a.Set(ctx, data))
	if chunk, _, _ := s.Get(ctx, "a/0", ByteRange{}); hex.EncodeToString(chunk) != "000000000000f87f000000000000f87f" {
		t.Errorf("stored %x", chunk)
	}
}

// zarr-python 2 stored integer fill values for variable-length strings (0
// when none was given). zarr-python 3.4.2 opens such arrays in both
// formats, reads the integer as its decimal text and writes that text back
// (#84).
func TestStringIntegerFill(t *testing.T) {
	ctx := context.Background()
	short := func(s string) string {
		if len(s) > 30 {
			return fmt.Sprintf("%d digits", len(s))
		}
		return s
	}
	for _, c := range []struct{ name, key, doc string }{
		{"v2", "s/.zarray", `{"chunks":[2],"compressor":null,"dtype":"|O","fill_value":0,"filters":[{"id":"vlen-utf8"}],"order":"C","shape":[2],"zarr_format":2}`},
		{"v3", "s/zarr.json", `{"shape":[2],"data_type":"string","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"vlen-utf8","configuration":{}}],"attributes":{},"zarr_format":3,"node_type":"array"}`},
	} {
		store := NewMemoryStore()
		if err := store.Set(ctx, c.key, []byte(c.doc)); err != nil {
			t.Fatal(err)
		}
		a, err := OpenArray(ctx, store, "s", nil)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		got, err := a.ReadAll(ctx)
		if err != nil || !slices.Equal(got.Strings, []string{"0", "0"}) {
			t.Errorf("%s: read %q, %v; want [0 0]", c.name, got.Strings, err)
		}
		if err := a.Resize(ctx, []uint64{3}); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		doc, _, _ := store.Get(ctx, c.key, ByteRange{})
		if !strings.Contains(string(doc), `"fill_value": "0"`) {
			t.Errorf("%s: written back as\n%s", c.name, doc)
		}
	}
	for in, want := range map[string]string{
		`0`: "0", `-0`: "0", `7`: "7", `-3`: "-3", ` 5`: "5", `"x"`: "x",
		`12345678901234567890123`: "12345678901234567890123",

		strings.Repeat("9", 4300): strings.Repeat("9", 4300),
		// Python refuses integers of more than 4300 digits.
		strings.Repeat("9", 4301): "",

		// zarr-python reads floats and booleans through Python's str
		// too ("1.5", "100.0", "nan", "True"). No writer is known to
		// store them, so they stay refused.
		`1.5`: "", `0.0`: "", `1e2`: "", `NaN`: "", `true`: "",
		`[1]`: "", `{}`: "", `-`: "", `01`: "",
	} {
		f, err := parseFillValue(json.RawMessage(in), MustDataType("string"))
		switch {
		case want == "" && err == nil:
			t.Errorf("%s: accepted as %q", short(in), short(f.str))
		case want != "" && err != nil:
			t.Errorf("%s: refused", short(in))
		case f.str != want:
			t.Errorf("%s: read as %q, want %q", short(in), short(f.str), short(want))
		}
	}
}

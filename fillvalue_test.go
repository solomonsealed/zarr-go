package zarr

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"math"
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
		if _, err := parseV2Fill(json.RawMessage(tc.in), MustDataType(tc.dt)); (err == nil) != tc.ok {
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

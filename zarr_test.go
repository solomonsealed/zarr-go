package zarr

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestParseSelection(t *testing.T) {
	shape := []uint64{10, 20, 30}
	for _, tc := range []struct {
		sel          string
		start, count []uint64
		squeeze      []bool
	}{
		{"", []uint64{0, 0, 0}, []uint64{10, 20, 30}, []bool{false, false, false}},
		{"2:5", []uint64{2, 0, 0}, []uint64{3, 20, 30}, []bool{false, false, false}},
		{"3, :, -5:", []uint64{3, 0, 25}, []uint64{1, 20, 5}, []bool{true, false, false}},
		{"[:4, 19]", []uint64{0, 19, 0}, []uint64{4, 1, 30}, []bool{false, true, false}},
		{"8:100", []uint64{8, 0, 0}, []uint64{2, 20, 30}, []bool{false, false, false}},
		{"-1", []uint64{9, 0, 0}, []uint64{1, 20, 30}, []bool{true, false, false}},
		{"..., 4", []uint64{0, 0, 4}, []uint64{10, 20, 1}, []bool{false, false, true}},
	} {
		s, c, q, err := ParseSelection(tc.sel, shape)
		if err != nil || !slices.Equal(s, tc.start) || !slices.Equal(c, tc.count) || !slices.Equal(q, tc.squeeze) {
			t.Errorf("ParseSelection(%q) = %v %v %v %v", tc.sel, s, c, q, err)
		}
	}
	for _, bad := range []string{"10", "1,2,3,4", "1:5:3", "x", "[1,2]"} {
		if _, _, _, err := ParseSelection(bad, shape); err == nil {
			t.Errorf("ParseSelection(%q) accepted", bad)
		}
	}
}

func TestParseSelector(t *testing.T) {
	sel, err := ParseSelector("::2, [3, -1, 3], [true, false], ..., -2")
	if err != nil {
		t.Fatal(err)
	}
	want := []DimSelector{SliceSelector{0, End, 2}, IndicesSelector{3, -1, 3}, MaskSelector{true, false}, Ellipsis, IndexSelector(-2)}
	if !reflect.DeepEqual(sel, want) {
		t.Errorf("got %#v", sel)
	}
	for _, bad := range []string{"1:2:3:4", "[1, true]", "[1", "a"} {
		if _, err := ParseSelector(bad); err == nil {
			t.Errorf("ParseSelector(%q) accepted", bad)
		}
	}
}

func TestHalfFloat(t *testing.T) {
	for _, f := range []float32{0, 1, -2.5, 65504, 6.103515625e-05, 5.960464477539063e-08} {
		if got := halfToFloat32(float32ToHalf(f)); got != f {
			t.Errorf("half round trip %v -> %v", f, got)
		}
	}
	if !math.IsNaN(float64(halfToFloat32(0x7e00))) || !math.IsInf(float64(halfToFloat32(0xfc00)), -1) {
		t.Error("half NaN/Inf")
	}
	for v, want := range map[float64]uint16{0.7: 0x399a, 65520: 0x7c00, 65519: 0x7bff, -0.1: 0xae66, 1e-8: 0} {
		if got := float64ToHalf(v); got != want {
			t.Errorf("float64ToHalf(%v) = %#04x, want %#04x", v, got, want)
		}
	}
}

func TestPythonFloatRepr(t *testing.T) {
	for f, want := range map[float64]string{0: "0.0", 1: "1.0", 0.1: "0.1", 1e16: "1e+16", 1234567890123456: "1234567890123456.0",
		1e-5: "1e-05", 0.0001: "0.0001", 1.5e300: "1.5e+300", 5e-324: "5e-324", 123.456: "123.456", -2.5: "-2.5"} {
		if got := pythonFloat(f); got != want {
			t.Errorf("pythonFloat(%v) = %s, want %s", f, got, want)
		}
	}
	if got := pythonFloat(math.Copysign(0, -1)); got != "-0.0" {
		t.Errorf("-0.0 -> %s", got)
	}
	b, _ := marshalPython(jsonObject{{"a", []any{1, "é😀\n"}}, {"b", jsonObject{}}}, 2)
	if want := "{\n  \"a\": [\n    1,\n    \"\\u00e9\\ud83d\\ude00\\n\"\n  ],\n  \"b\": {}\n}"; string(b) != want {
		t.Errorf("marshalPython = %s", b)
	}
}

func TestNDArrayJSON(t *testing.T) {
	n, _ := FromSlice([]uint64{3}, []float64{0, math.NaN(), 2.5})
	b, err := json.Marshal(n)
	if err != nil || string(b) != `{"shape":[3],"dtype":"float64","data":[0,null,2.5]}` {
		t.Errorf("json = %s, %v", b, err)
	}

	// Fields of structs, nested ones included, are converted as elements
	// are (#31).
	field := func(name, dt string) StructField { return StructField{Name: name, Type: MustDataType(dt)} }
	inner := Struct(field("x", "float32"), field("z", "complex128"), field("n", "int32"))
	outer := Struct(field("a", "float64"), field("c", "complex64"), StructField{Name: "b", Type: RawBytes(2)}, field("u", "uint8"), StructField{Name: "s", Type: inner})
	n, err = FromValues([]uint64{2}, outer, []map[string]any{
		{"a": math.Inf(1), "c": complex(float32(math.NaN()), 1), "b": []byte{1, 2}, "u": uint8(200),
			"s": map[string]any{"x": float32(math.NaN()), "z": complex(1, math.Inf(-1)), "n": int32(-3)}},
		{"a": 0.5, "c": complex64(2 - 1i), "b": []byte{0, 255}, "u": uint8(0),
			"s": map[string]any{"x": float32(-1.5), "z": complex128(0), "n": int32(7)}},
	})
	must(t, err)
	b, err = json.Marshal(n)
	want := `{"shape":[2],"dtype":"struct","data":[` +
		`{"a":null,"b":"AQI=","c":[null,1],"s":{"n":-3,"x":null,"z":[1,null]},"u":200},` +
		`{"a":0.5,"b":"AP8=","c":[2,-1],"s":{"n":7,"x":-1.5,"z":[0,0]},"u":0}]}`
	if err != nil || string(b) != want {
		t.Errorf("json = %s, %v\nwant   %s", b, err, want)
	}
}

// A panicking chunk source becomes an error instead of crashing the program.
type panickySource struct{}

func (panickySource) GetChunk(context.Context, []uint64, ByteRange) ([]byte, bool, error) {
	panic("boom")
}

func TestPanicInChunkReadIsAnError(t *testing.T) {
	doc := []byte(`{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"int8",
		"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},
		"chunk_key_encoding":{"name":"default"},"fill_value":0,"codecs":[{"name":"bytes"}]}`)
	arr, err := NewArray(doc, panickySource{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := arr.ReadAll(context.Background()); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Errorf("err = %v, want the panic as an error", err)
	}
}

// Attributes keep integers exact, as Python does, and accept Python's
// bare NaN.
func TestAttributeNumbers(t *testing.T) {
	attrs, err := Attributes([]byte(`{"attributes": {"big": 4611686018427387904, "neg": -5, "f": 1.5,
		"e": 1e3, "u": 18446744073709551615, "huge": 123456789012345678901234567890, "list": [1, {"x": 2.0}], "nan": NaN}}`))
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(attrs["nan"].(float64)) {
		t.Errorf("nan = %v", attrs["nan"])
	}
	delete(attrs, "nan")
	want := map[string]any{
		"big": int64(4611686018427387904), "neg": int64(-5), "f": 1.5, "e": 1000.0,
		"u": uint64(18446744073709551615), "huge": json.Number("123456789012345678901234567890"),
		"list": []any{int64(1), map[string]any{"x": 2.0}},
	}
	if !reflect.DeepEqual(attrs, want) {
		t.Errorf("attributes = %#v", attrs)
	}
}

// must fails the test if err is not nil.
func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// nonFiniteAttrs holds Python's bare non-finite tokens, nested, beside
// strings spelled like the markers they were once decoded to and a number
// spelled like the marks pythonNonFinite tries first (Python reads it as
// inf).
const nonFiniteAttrs = `{"n": NaN, "i": [Infinity, [-Infinity, NaN]], "o": {"x": -Infinity}, ` +
	`"s": "\u0000zarr:NaN", "t": ["\u0000zarr:Infinity", "\u0000zarr:-Infinity"], "e": 1E+999999990}`

// nonFiniteValues is nonFiniteAttrs as Go reads it.
const nonFiniteValues = `map[string]interface {}{"e":+Inf, "i":[]interface {}{+Inf, []interface {}{-Inf, NaN}}, "n":NaN, ` +
	`"o":map[string]interface {}{"x":-Inf}, "s":"\x00zarr:NaN", "t":[]interface {}{"\x00zarr:Infinity", "\x00zarr:-Infinity"}}`

// An array whose attributes hold non-finite numbers, opened directly or
// through consolidated metadata and resized, writes them back as Python
// does: bare, beside strings that look like the markers once used.
func TestNonFiniteAttributes(t *testing.T) {
	ctx := context.Background()
	const zarray = `{"zarr_format": 2, "shape": [3], "chunks": [2], "dtype": "<f4", "fill_value": 0.0, "order": "C", "filters": null, "compressor": null}`
	const zarrJSON = `{"zarr_format": 3, "node_type": "array", "shape": [3], "data_type": "float32", ` +
		`"chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}}, ` +
		`"chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": 0.0, ` +
		`"codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "attributes": ` + nonFiniteAttrs + `}`
	for _, format := range []int{3, 2} {
		for _, via := range []string{"array", "consolidated"} {
			t.Run(fmt.Sprintf("v%d/%s", format, via), func(t *testing.T) {
				st := NewMemoryStore()
				docs := map[string]string{"zarr.json": `{"zarr_format": 3, "node_type": "group", "attributes": {}}`, "a/zarr.json": zarrJSON}
				if format == 2 {
					docs = map[string]string{".zgroup": `{"zarr_format": 2}`, "a/.zarray": zarray, "a/.zattrs": nonFiniteAttrs}
				}
				for k, v := range docs {
					must(t, st.Set(ctx, k, []byte(v)))
				}
				open := func() *Array {
					t.Helper()
					if via == "array" {
						a, err := OpenArray(ctx, st, "a", nil)
						must(t, err)
						return a
					}
					g, err := OpenGroup(ctx, st, "", nil)
					must(t, err)
					if !g.Consolidated() {
						t.Fatal("not consolidated")
					}
					n, err := g.Member(ctx, "a")
					must(t, err)
					return n.(*Array)
				}
				if via == "consolidated" {
					_, err := ConsolidateMetadata(ctx, st, "")
					must(t, err)
				}
				a := open()
				if got := fmt.Sprintf("%#v", a.Attributes()); got != nonFiniteValues {
					t.Errorf("attributes read:\n%s\nwant\n%s", got, nonFiniteValues)
				}
				must(t, a.Resize(ctx, []uint64{5}))
				name := "a/zarr.json"
				if format == 2 {
					name = "a/.zattrs"
				}
				doc, _, err := st.Get(ctx, name, ByteRange{})
				must(t, err)
				v, err := parseOrdered(doc)
				must(t, err)
				if format == 3 {
					v, _ = v.(jsonObject).get("attributes")
				}
				got, err := marshalPython(v, -1)
				must(t, err)
				want := strings.Replace(nonFiniteAttrs, "1E+999999990", "Infinity", 1)
				if string(got) != want {
					t.Fatalf("attributes written:\n%s\nwant\n%s", got, want)
				}
				a, err = OpenArray(ctx, st, "a", nil)
				must(t, err)
				if got := fmt.Sprintf("%#v", a.Attributes()); got != nonFiniteValues {
					t.Fatalf("attributes read back:\n%s\nwant\n%s", got, nonFiniteValues)
				}
			})
		}
	}
}

// Python's non-finite tokens are only read outside strings, standing
// alone; json.RawMessage values keep them as written.
func TestPythonNonFinite(t *testing.T) {
	for _, doc := range []string{`[-NaN]`, `[NaN1]`, `[1NaN]`, `[Infinityx]`, `[+Infinity]`, `[NaN.5]`, `[--Infinity]`, `[nan]`} {
		if v, err := parseOrdered([]byte(doc)); err == nil {
			t.Errorf("%s read as %#v", doc, v)
		}
		if _, err := decodeAttributes([]byte(`{"a": ` + doc + `}`)); err == nil {
			t.Errorf("attributes %s read", doc)
		}
	}
	for doc, want := range map[string]string{
		`[NaN,Infinity,-Infinity, "NaN", "-Infinity", 1E+999999990, 2E+9999999900]`: `[]interface {}{NaN, +Inf, -Inf, "NaN", "-Infinity", "1E+999999990", "2E+9999999900"}`,
		`NaN`:        `NaN`,
		`-Infinity`:  `-Inf`,
		` Infinity `: `+Inf`,
	} {
		v, err := parseOrdered([]byte(doc))
		must(t, err)
		if got := fmt.Sprintf("%#v", v); got != want {
			t.Errorf("%s read as %s", doc, got)
		}
	}
	var raw struct {
		A json.RawMessage
		B map[string]json.RawMessage
		C []CodecSpec
		D *struct{ E json.RawMessage }
		F []json.RawMessage
		G string
	}
	must(t, unmarshalPython([]byte(`{"A": [NaN, "NaN", 1E+999999990], "B": {"k": {"v": -Infinity}}, `+
		`"C": [{"name": "c", "configuration": {"o": Infinity}}, "d"], "D": {"E": NaN}, "F": [-Infinity], "G": "Infinity"}`), &raw))
	got := fmt.Sprintf("%s %s %s %s %s %s %q", raw.A, raw.B["k"], raw.C[0].Configuration, raw.C[1].Name, raw.D.E, raw.F[0], raw.G)
	if want := `[NaN, "NaN", 1E+999999990] {"v": -Infinity} {"o": Infinity} d NaN -Infinity "Infinity"`; got != want {
		t.Errorf("raw values:\n%s\nwant\n%s", got, want)
	}
	var shape struct {
		Shape []uint64 `json:"shape"`
	}
	if err := unmarshalPython([]byte(`{"shape": [NaN]}`), &shape); err == nil {
		t.Errorf("shape [NaN] read as %v", shape.Shape)
	}
	// json.Number values hold the tokens too (codec configurations, #41),
	// which strconv.ParseFloat reads; float64 values refuse them.
	var nums struct{ N, I, M json.Number }
	must(t, unmarshalPython([]byte(`{"N": NaN, "I": -Infinity, "M": 1E+999999990}`), &nums))
	if got := fmt.Sprint(nums.N, " ", nums.I, " ", nums.M); got != "NaN -Infinity 1E+999999990" {
		t.Errorf("numbers read as %s", got)
	}
	var f struct{ F float64 }
	if err := unmarshalPython([]byte(`{"F": NaN}`), &f); err == nil {
		t.Errorf("float64 read NaN as %v", f.F)
	}
}

// Attributes given as typed slices and maps, or json.RawMessage, are
// copied when set: changing them afterwards changes neither the handle's
// attributes nor what later writes store. Attributes returns copies.
func TestAttributesSnapshot(t *testing.T) {
	ctx := context.Background()
	const want = `{"counts": {"x": 1}, "labels": ["a", "b"], "nested": {"inner": [1]}, "raw": [1, 2]}`
	wantValues := map[string]any{
		"counts": map[string]any{"x": int64(1)}, "labels": []any{"a", "b"},
		"nested": map[string]any{"inner": []any{int64(1)}}, "raw": []any{int64(1), int64(2)},
	}
	check := func(t *testing.T, what string, raw any, values map[string]any) {
		t.Helper()
		if b, err := marshalPython(raw, -1); err != nil || string(b) != want {
			t.Errorf("%s: stored as %s (%v), want %s", what, b, err, want)
		}
		if !reflect.DeepEqual(values, wantValues) {
			t.Errorf("%s: attributes %#v", what, values)
		}
	}
	for _, format := range []int{3, 2} {
		t.Run(fmt.Sprintf("v%d", format), func(t *testing.T) {
			st := NewMemoryStore()
			g, err := CreateGroup(ctx, st, "", GroupSpec{ZarrFormat: format}, nil)
			must(t, err)
			a, err := CreateArray(ctx, st, "a", ArraySpec{ZarrFormat: format, Shape: []uint64{2}, DataType: "int8"}, nil)
			must(t, err)
			labels, counts, raw, inner := []string{"a", "b"}, map[string]int{"x": 1}, json.RawMessage(`[1, 2]`), []int{1}
			attrs := func() map[string]any {
				return map[string]any{"labels": labels, "counts": counts, "raw": raw, "nested": map[string]any{"inner": inner}}
			}
			must(t, a.SetAttributes(ctx, attrs()))
			must(t, g.SetAttributes(ctx, attrs()))
			labels[0], counts["x"], counts["y"], raw[1], inner[0] = "changed", 2, 3, '9', 9
			must(t, a.Resize(ctx, []uint64{3}))
			check(t, "array", arrayAttrs(a), a.Attributes())
			check(t, "group", groupAttrs(g), g.Attributes())
			// Attributes returns copies.
			for _, n := range []Node{a, g} {
				got := n.Attributes()
				got["labels"].([]any)[0], got["counts"].(map[string]any)["y"], got["extra"] = "changed", 3, true
			}
			check(t, "array after changing a copy", arrayAttrs(a), a.Attributes())
			check(t, "group after changing a copy", groupAttrs(g), g.Attributes())
			a, err = OpenArray(ctx, st, "a", nil)
			must(t, err)
			check(t, "array reopened", arrayAttrs(a), a.Attributes())
			g, err = OpenGroup(ctx, st, "", nil)
			must(t, err)
			check(t, "group reopened", groupAttrs(g), g.Attributes())
		})
	}
}

// Datetimes convert as NumPy 2.5.5 casts them between units: rounded
// down (before 1970 too, and with scale factors), with counts beyond int64,
// or equal to NaT's, refused instead of wrapped.
func TestTimeConversions(t *testing.T) {
	at := func(s string) time.Time {
		v, err := time.Parse(time.RFC3339Nano, s)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	ns, ps := Datetime64("ns", 1), Datetime64("ps", 1)
	// From times to counts.
	for _, c := range []struct {
		time   string
		dt     DataType
		count  int64
		refuse string // part of the error, if refused
	}{
		{"1969-12-31T23:59:59Z", Datetime64("s", 2), -1, ""},
		{"1969-12-31T23:59:59.5Z", Datetime64("s", 1), -1, ""},
		{"1969-12-31T23:59:59.999999999Z", Datetime64("ms", 3), -1, ""},
		{"1969-12-31T23:59:59.999999999Z", Datetime64("ps", 3), -334, ""},
		{"1969-06-15T00:00:00Z", Datetime64("Y", 1), -1, ""},
		{"1969-06-15T00:00:00Z", Datetime64("Y", 2), -1, ""},
		{"1969-06-15T00:00:00Z", Datetime64("M", 5), -2, ""},
		{"1969-12-31T00:00:00Z", Datetime64("W", 2), -1, ""},
		{"1970-01-01T00:00:00.000000001Z", Datetime64("ps", 1000), 1, ""},
		{"3000-01-01T00:00:00Z", Datetime64("ns", 1e9), 32503680000, ""},
		{"2262-04-11T23:47:16.854775807Z", ns, math.MaxInt64, ""},
		{"1677-09-21T00:12:43.145224193Z", ns, -math.MaxInt64, ""},
		{"2262-04-11T23:47:16.854775808Z", ns, 0, "too far"},
		{"2025-01-01T00:00:00Z", ps, 0, "too far"},
		{"1677-09-21T00:12:43.145224192Z", ns, 0, "NaT"},
	} {
		n, err := FromValues([]uint64{1}, c.dt, []time.Time{at(c.time)})
		name := c.time + " in " + timeUnitName(c.dt)
		if c.refuse != "" {
			if err == nil || !strings.Contains(err.Error(), c.refuse) {
				t.Errorf("%s: %v, want an error saying %q", name, err, c.refuse)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if v, _ := n.Values(); v.([]int64)[0] != c.count {
			t.Errorf("%s = %d, want %d", name, v.([]int64)[0], c.count)
		}
	}
	// From counts to times.
	for _, c := range []struct {
		count int64
		dt    DataType
		time  time.Time // zero if refused
	}{
		{-1, ps, at("1969-12-31T23:59:59.999999999Z")},
		{-1001, ps, at("1969-12-31T23:59:59.999999998Z")},
		{-1, Datetime64("s", 2), at("1969-12-31T23:59:58Z")},
		{-2, Datetime64("M", 5), at("1969-03-01T00:00:00Z")},
		{-1, Datetime64("Y", 2), at("1968-01-01T00:00:00Z")},
		{1 << 40, Datetime64("ns", 1e9), time.Unix(1<<40, 0).UTC()},
		{math.MaxInt64, Datetime64("as", 1), at("1970-01-01T00:00:09.223372036Z")},
		// NumPy overflows converting this one to nanoseconds.
		{-math.MaxInt64, Datetime64("as", 1), at("1969-12-31T23:59:50.776627963Z")},
		{1 << 62, Datetime64("W", 1), time.Time{}},
		{1 << 61, Datetime64("D", 7), time.Time{}},
		{math.MaxInt64, Datetime64("Y", 1), time.Time{}},
		{-math.MaxInt64, Datetime64("M", 3), time.Time{}},
		{math.MaxInt64, Datetime64("ns", 1e9), time.Time{}},
	} {
		n, err := FromValues([]uint64{1}, c.dt, []int64{c.count})
		if err != nil {
			t.Fatal(err)
		}
		got, err := n.Times()
		name := fmt.Sprintf("%d %s", c.count, timeUnitName(c.dt))
		switch {
		case c.time.IsZero():
			if err == nil {
				t.Errorf("%s = %v, want an error", name, got[0])
			}
		case err != nil:
			t.Errorf("%s: %v", name, err)
		case !got[0].Equal(c.time):
			t.Errorf("%s = %v, want %v", name, got[0], c.time)
		}
	}
	// Generic units have no length.
	generic := Datetime64("generic", 1)
	if _, err := FromValues([]uint64{1}, generic, []time.Time{at("2020-01-01T00:00:00Z")}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("time in generic units: %v", err)
	}
	if n, err := FromValues([]uint64{1}, generic, []int64{5}); err != nil {
		t.Error(err)
	} else if _, err := n.Times(); !errors.Is(err, ErrUnsupported) {
		t.Errorf("Times in generic units: %v", err)
	}
	// From durations to counts, which must be exact.
	for _, c := range []struct {
		d      time.Duration
		dt     DataType
		count  int64
		refuse string
	}{
		{time.Nanosecond, Timedelta64("ps", 1), 1000, ""},
		{3 * time.Nanosecond, Timedelta64("ps", 3), 1000, ""},
		{time.Millisecond, Timedelta64("as", 1), 1e15, ""},
		{-2 * time.Second, Timedelta64("s", 2), -1, ""},
		{0, Timedelta64("W", math.MaxInt32), 0, ""},
		{time.Nanosecond, Timedelta64("ps", 3), 0, "not a multiple"},
		{-time.Second, Timedelta64("s", 2), 0, "not a multiple"},
		{time.Hour, Timedelta64("W", math.MaxInt32), 0, "not a multiple"},
		{math.MaxInt64, Timedelta64("W", math.MaxInt32), 0, "not a multiple"},
		{-math.MaxInt64, Timedelta64("W", math.MaxInt32), 0, "not a multiple"},
		{1 << 62, Timedelta64("ps", 1), 0, "too long"},
		{math.MinInt64, Timedelta64("ns", 1), 0, "NaT"},
	} {
		n, err := FromValues([]uint64{1}, c.dt, []time.Duration{c.d})
		name := fmt.Sprintf("%v in %s", c.d, timeUnitName(c.dt))
		if c.refuse != "" {
			if err == nil || !strings.Contains(err.Error(), c.refuse) {
				t.Errorf("%s: %v, want an error saying %q", name, err, c.refuse)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if v, _ := n.Values(); v.([]int64)[0] != c.count {
			t.Errorf("%s = %d, want %d", name, v.([]int64)[0], c.count)
		}
	}
}

type celsius float32

func TestFromValues(t *testing.T) {
	// Element counts that overflow uint64 are not 0.
	for _, shape := range [][]uint64{{1 << 32, 1 << 32}, {1 << 63, 2, 0x7}} {
		if n, err := FromSlice(shape, []uint8{}); err == nil {
			t.Errorf("FromSlice(%v, none) = %v", shape, n.Shape)
		}
		if n, err := FromStrings(shape, nil); err == nil {
			t.Errorf("FromStrings(%v, none) = %v", shape, n.Shape)
		}
	}
	if n, err := FromSlice([]uint64{1 << 32, 0, 1 << 32}, []uint8{}); err != nil || n.Len() != 0 {
		t.Errorf("FromSlice with a zero length: %v, %v", n, err)
	}
	// Named types.
	n, err := FromSlice([]uint64{2}, []celsius{1.5, -2})
	if err != nil || n.DataType.Name != "float32" {
		t.Fatalf("FromSlice(named) = %v, %v", n, err)
	}
	// float16 and bfloat16 from float64.
	for _, name := range []string{"float16", "bfloat16", "float8_e4m3fn"} {
		n, err := FromValues([]uint64{3}, MustDataType(name), []float64{1, -0.5, 2})
		if err != nil {
			t.Fatal(err)
		}
		vals, _ := n.Values()
		if !reflect.DeepEqual(vals, []float32{1, -0.5, 2}) {
			t.Errorf("%s values = %v", name, vals)
		}
	}
	// Sub-byte integers keep the low bits.
	n, _ = FromValues([]uint64{3}, MustDataType("int4"), []int{-1, 7, -8})
	if !slices.Equal(n.Data, []byte{0x0f, 0x07, 0x08}) {
		t.Errorf("int4 data = % x", n.Data)
	}
	if vals, _ := n.Values(); !reflect.DeepEqual(vals, []int8{-1, 7, -8}) {
		t.Errorf("int4 values = %v", vals)
	}
	if _, err := FromValues([]uint64{1}, MustDataType("int4"), []int{8}); err == nil {
		t.Error("int4 accepted 8")
	}
	// Datetimes from time.Time, timedeltas from Duration.
	ts := time.Date(2020, 1, 2, 3, 4, 5, 0, time.UTC)
	n, err = FromValues([]uint64{2}, Datetime64("s", 1), []time.Time{ts, {}})
	if err != nil {
		t.Fatal(err)
	}
	if vals, _ := n.Values(); !reflect.DeepEqual(vals, []int64{ts.Unix(), math.MinInt64}) {
		t.Errorf("datetime values = %v", vals)
	}
	times, _ := n.Times()
	if !times[0].Equal(ts) || !times[1].IsZero() {
		t.Errorf("Times = %v", times)
	}
	n, err = FromValues([]uint64{1}, Timedelta64("ms", 10), []time.Duration{50 * time.Millisecond})
	if err != nil || n.Data[0] != 5 {
		t.Errorf("timedelta = % x, %v", n.Data, err)
	}
	// Fixed-length strings and bytes, structs.
	n, _ = FromValues([]uint64{2}, FixedLengthUTF32(3), []string{"héé", "a"})
	if vals, _ := n.Values(); !reflect.DeepEqual(vals, []string{"héé", "a"}) {
		t.Errorf("utf32 values = %v", vals)
	}
	if _, err := FromValues([]uint64{1}, FixedLengthUTF32(2), []string{"abc"}); err == nil {
		t.Error("too long string accepted")
	}
	st := Struct(StructField{Name: "a", Type: MustDataType("int16")}, StructField{Name: "b", Type: MustDataType("float32")})
	n, err = FromValues([]uint64{2}, st, []map[string]any{{"a": 3, "b": 1.5}, {"b": -1}})
	if err != nil {
		t.Fatal(err)
	}
	f, _ := n.Field("a")
	if vals, _ := f.Values(); !reflect.DeepEqual(vals, []int16{3, 0}) {
		t.Errorf("field a = %v", vals)
	}
	vals, _ := n.Values()
	if got := vals.([]map[string]any)[0]["b"]; got != float32(1.5) {
		t.Errorf("struct values = %v", vals)
	}
}

func TestDataTypeJSON(t *testing.T) {
	for _, s := range []string{`"bool"`, `"int4"`, `"bfloat16"`, `"complex_float8_e4m3fn"`, `"r16"`,
		`{"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}}`,
		`{"name": "struct", "configuration": {"fields": [{"name": "a", "data_type": "int8"}]}}`} {
		dt, err := ParseDataTypeJSON(json.RawMessage(s))
		if err != nil {
			t.Fatalf("%s: %v", s, err)
		}
		b, _ := marshalPython(dt.v3JSON(), -1)
		if string(b) != s {
			t.Errorf("%s rendered as %s", s, b)
		}
	}
	if _, err := ParseDataType("float7"); err == nil {
		t.Error("float7 accepted")
	}
	for _, s := range []string{`"<f8"`, `">i2"`, `"|b1"`, `"<U4"`, `"|S3"`, `"|V2"`, `"<M8[10ms]"`, `[["a", "<i4"], ["b", "|u1"]]`} {
		dt, big, err := parseV2DataType(json.RawMessage(s), "")
		if err != nil {
			t.Fatalf("%s: %v", s, err)
		}
		v, _ := dt.v2JSON(big)
		b, _ := marshalPython(v, -1)
		if string(b) != s {
			t.Errorf("%s rendered as %s", s, b)
		}
	}
}

func TestMortonOrder(t *testing.T) {
	got := mortonOrder([]uint64{3, 2})
	want := [][]uint64{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {2, 1}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("3x2 = %v", got)
	}
	got = mortonOrder([]uint64{2, 3, 2})
	want = [][]uint64{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}, {0, 2, 0}, {1, 2, 0}, {0, 2, 1}, {1, 2, 1}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("2x3x2 = %v", got)
	}
	// Both paths (enumerating codes, and sorting coordinates by code when
	// the grid fills little of its power-of-two box) give zarr-python's
	// order: decode z = 0, 1, 2, ... and keep the coordinates in the grid.
	sparse := 0
	rng := rand.New(rand.NewPCG(1, 2))
	grids := [][]uint64{{100, 1}, {1, 9}, {33}, {5, 7, 3}, {3, 3, 3, 3, 3}, {9, 9, 9}, {5, 1, 7, 1, 3}, {17, 2, 3}, {1}, {}}
	for range 200 {
		g := make([]uint64, 1+rng.IntN(5))
		pow2 := rng.IntN(2) == 0 // sizes just past a power of two waste most codes
		for d := range g {
			if g[d] = 1 + rng.Uint64N(9); pow2 {
				g[d] = 1<<rng.IntN(5) + 1
			}
		}
		grids = append(grids, g)
	}
	for _, g := range grids {
		got, want := mortonOrder(g), mortonReference(g)
		if len(got) != len(want) {
			t.Errorf("%v: %d coordinates, want %d", g, len(got), len(want))
			continue
		}
		for i := range want {
			if !slices.Equal(got[i], want[i]) {
				t.Errorf("%v: coordinate %d is %v, want %v", g, i, got[i], want[i])
				break
			}
		}
		total := 0
		for _, n := range g {
			if n > 1 {
				total += bits.Len64(n - 1)
			}
		}
		if uint64(1)<<total > 4*numElements(g) {
			sparse++
		}
	}
	if sparse < 20 {
		t.Errorf("only %d grids took the sparse path", sparse)
	}
}

// mortonReference is zarr-python's morton_order_iter: decode z = 0, 1, 2,
// ... (bits interleaved, dimension 0 least significant, dimensions dropping
// out once their coordinates have no more bits) and keep those in the grid.
func mortonReference(grid []uint64) [][]uint64 {
	nbits := make([]int, len(grid))
	maxBits := 0
	for d, n := range grid {
		for 1<<nbits[d] < n {
			nbits[d]++
		}
		maxBits = max(maxBits, nbits[d])
	}
	var out [][]uint64
	for z := uint64(0); uint64(len(out)) < numElements(grid); z++ {
		c := make([]uint64, len(grid))
		in := 0
		for b := 0; b < maxBits; b++ {
			for d := range grid {
				if b < nbits[d] {
					c[d] |= (z >> in & 1) << b
					in++
				}
			}
		}
		inside := true
		for d := range c {
			inside = inside && c[d] < grid[d]
		}
		if inside {
			out = append(out, c)
		}
	}
	return out
}

package zarr

import (
	"bytes"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
)

// slowMarkExponent is the exponent of the marks as pythonNonFinite chose it
// before: a zero added for as long as the document held the result, with a
// search of the whole document for each one.
func slowMarkExponent(raw []byte) string {
	exp := "E+999999990"
	for bytes.Contains(raw, []byte(exp)) {
		exp += "0"
	}
	return exp
}

// TestNonFiniteMarkExponent checks that the marks for bare NaN and Infinity
// tokens have an exponent the document does not hold: E+99999999 and one
// zero more than follow it anywhere.
func TestNonFiniteMarkExponent(t *testing.T) {
	check := func(doc string) {
		t.Helper()
		_, marks, _ := pythonNonFinite([]byte(doc))
		want := slowMarkExponent([]byte(doc))
		for i, mark := range marks {
			if mark != strconv.Itoa(i+1)+want {
				t.Fatalf("%q: mark %q, want %q", doc, mark, strconv.Itoa(i+1)+want)
			}
			if strings.Contains(doc, mark) {
				t.Fatalf("%q holds its mark %q", doc, mark)
			}
		}
	}
	for _, doc := range []string{
		``,
		`[NaN]`,
		`[NaN, 1E+99999999]`,
		`[NaN, 1E+999999990]`,
		`[NaN, 1E+9999999900, "E+999999990"]`,
		`[NaN, "E+999999990E+99999999000E+9999999900"]`,
		`[NaN, "E+99999999E+99999999E+999999990000"]`,
		`E+99999999`,
		`E+9999999900000`,
		`E+9999999`,
	} {
		check(doc)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	parts := []string{"E+99999999", "0", "00", "0000", "9", "E+", "NaN", ",", " "}
	for range 20000 {
		var doc strings.Builder
		for range rng.IntN(12) {
			doc.WriteString(parts[rng.IntN(len(parts))])
		}
		check(doc.String())
	}
}

// TestNonFiniteLongRun reads a document whose only free exponent is past a
// long run of zeros.
func TestNonFiniteLongRun(t *testing.T) {
	const zeros = 100_000
	v, err := parseOrdered([]byte(`{"a":NaN,"b":"E+99999999` + strings.Repeat("0", zeros) + `"}`))
	must(t, err)
	obj, _ := v.(jsonObject)
	a, _ := obj.get("a")
	b, _ := obj.get("b")
	if f, ok := a.(float64); !ok || !math.IsNaN(f) {
		t.Errorf("a = %#v, want NaN", a)
	}
	if s, _ := b.(string); len(s) != len("E+99999999")+zeros {
		t.Errorf("b has %d bytes", len(s))
	}
}

// BenchmarkNonFiniteMarks reads documents with a bare NaN and a run of
// zeros after E+99999999. The time is in proportion to the document's
// size.
func BenchmarkNonFiniteMarks(b *testing.B) {
	for _, n := range []int{16_000, 128_000, 1_024_000} {
		doc := []byte(`{"a":NaN,"b":"E+99999999` + strings.Repeat("0", n) + `"}`)
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			b.SetBytes(int64(len(doc)))
			for b.Loop() {
				if _, err := parseOrdered(doc); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

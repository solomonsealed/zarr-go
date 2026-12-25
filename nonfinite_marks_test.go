package zarr

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
)

// TestNonFiniteMarkExponent checks that the marks for bare NaN and Infinity
// tokens have an exponent the document does not hold, that they overflow
// float64, and that they stay short.
func TestNonFiniteMarkExponent(t *testing.T) {
	check := func(doc string) {
		t.Helper()
		_, marks, _ := pythonNonFinite([]byte(doc))
		for i, mark := range marks {
			digits, ok := strings.CutPrefix(mark, strconv.Itoa(i+1)+"E+99999999")
			if !ok || len(digits) != len(strconv.Itoa(strings.Count(doc, "E+99999999"))) {
				t.Fatalf("%q: mark %q", doc, mark)
			}
			if strings.Contains(doc, mark[1:]) {
				t.Fatalf("%q holds the exponent of its mark %q", doc, mark)
			}
			if _, err := strconv.ParseFloat(mark, 64); err == nil {
				t.Fatalf("mark %q does not overflow float64", mark)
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
	// Worst case: the n occurrences are followed by the n lowest numbers,
	// which leaves only the highest candidate.
	for _, n := range []int{1, 9, 10, 99, 100, 1000} {
		width := len(strconv.Itoa(n))
		var doc strings.Builder
		for i := range n {
			fmt.Fprintf(&doc, "E+99999999%0*d", width, i)
		}
		check(doc.String())
	}
	rng := rand.New(rand.NewPCG(3, 4))
	parts := []string{"E+99999999", "0", "00", "0000", "1", "2", "9", "E+", "NaN", ",", " "}
	for range 20000 {
		var doc strings.Builder
		for range rng.IntN(12) {
			doc.WriteString(parts[rng.IntN(len(parts))])
		}
		check(doc.String())
	}
}

// TestNonFiniteLongRun reads a document with a long run of zeros after the
// exponent the marks begin with.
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

// manyNonFinite is a document of about size bytes, half of it a run of
// zeros after E+99999999 and half bare NaN tokens. It holds size/8+1 tokens.
func manyNonFinite(size int) []byte {
	return []byte(`{"b":"E+99999999` + strings.Repeat("0", size/2) + `","a":[NaN` + strings.Repeat(",NaN", size/8) + `]}`)
}

// TestNonFiniteManyMarks bounds the memory used to read a document with a
// long run of zeros and many NaN tokens: marks as long as the run took
// 763 MiB for these 64 kB.
func TestNonFiniteManyMarks(t *testing.T) {
	const size = 64_000
	doc := manyNonFinite(size)
	var v any
	var err error
	got := allocated(func() { v, err = parseOrdered(doc) })
	must(t, err)
	if got > 16<<20 {
		t.Errorf("reading %d bytes allocated %d bytes", len(doc), got)
	}
	obj, _ := v.(jsonObject)
	a, _ := obj.get("a")
	list, _ := a.([]any)
	if len(list) != size/8+1 {
		t.Fatalf("a has %d elements, want %d", len(list), size/8+1)
	}
	for i, e := range list {
		if f, ok := e.(float64); !ok || !math.IsNaN(f) {
			t.Fatalf("a[%d] = %#v, want NaN", i, e)
		}
	}
}

// BenchmarkNonFiniteMarks reads documents with a run of zeros after
// E+99999999, and one bare NaN or as many as fill the other half. The time
// is in proportion to the document's size.
func BenchmarkNonFiniteMarks(b *testing.B) {
	bench := func(name string, doc []byte) {
		b.Run(name, func(b *testing.B) {
			b.SetBytes(int64(len(doc)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parseOrdered(doc); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	for _, n := range []int{16_000, 128_000, 1_024_000} {
		bench("one/"+strconv.Itoa(n), []byte(`{"a":NaN,"b":"E+99999999`+strings.Repeat("0", n)+`"}`))
		bench("many/"+strconv.Itoa(n), manyNonFinite(n))
	}
}

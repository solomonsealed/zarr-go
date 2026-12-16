package consistency

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// TestDatetimeConversions compares Go's conversions between times and
// datetime64 counts with NumPy's casts between units, on random times and
// counts in every unit with assorted scale factors: before and after 1970,
// near the limits of int64 nanoseconds and far beyond (counts of years and
// months within 10 billion years, and scaled units within int64
// nanoseconds, which NumPy gets wrong beyond). Where NumPy gives NaT, Go
// must refuse. Where NumPy refuses a cast as an overflow, Go may
// still convert it (NumPy also overflows in intermediate steps, as when
// converting counts near the int64 limits in attoseconds): there Go must
// give the exact result, rounded down, or refuse if that is beyond int64
// counts or the times Go converts.
func TestDatetimeConversions(t *testing.T) {
	o := pythonOracle(t)
	rng := rand.New(rand.NewSource(seedOf(t.Name()) + *randomSeed))
	units := []string{"Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"}
	scales := []int{1, 1, 1, 2, 3, 7, 10, 1000, 1e9}
	// NumPy computes its conversion factors in int64 nanoseconds, and gets
	// them wrong (silently) for scaled units longer than that holds, such
	// as 10^9 days.
	nanos := map[string]float64{"W": 6048e11, "D": 864e11, "h": 36e11, "m": 6e10, "s": 1e9}
	randType := func() zarr.DataType {
		for {
			unit, scale := units[rng.Intn(len(units))], scales[rng.Intn(len(scales))]
			if nanos[unit]*float64(scale) < math.MaxInt64 {
				return zarr.Datetime64(unit, scale)
			}
		}
	}
	name := func(dt zarr.DataType) string {
		if dt.ScaleFactor > 1 {
			return fmt.Sprintf("%d%s", dt.ScaleFactor, dt.Unit)
		}
		return dt.Unit
	}
	type timeCase struct {
		t  time.Time
		dt zarr.DataType
	}
	type countCase struct {
		count int64
		dt    zarr.DataType
	}
	var times []timeCase
	var counts []countCase
	var reqTimes, reqCounts [][]any
	for len(times) < 3000 {
		var sec int64
		switch rng.Intn(4) {
		case 0: // around 1970
			sec = rng.Int63n(2e5) - 1e5
		case 1: // within the range of int64 nanoseconds
			sec = rng.Int63n(18e9) - 9e9
		case 2: // at its limits
			sec = []int64{9223372036, -9223372037}[rng.Intn(2)] + rng.Int63n(3) - 1
		default: // within 31 million years
			sec = rng.Int63n(2e15) - 1e15
		}
		nsec := rng.Int63n(1e9)
		if x := new(big.Int).Add(new(big.Int).Mul(big.NewInt(sec), big.NewInt(1e9)), big.NewInt(nsec)); !x.IsInt64() || x.Int64() == math.MinInt64 {
			nsec = 0 // NumPy holds it in seconds
		}
		tm := time.Unix(sec, nsec).UTC()
		if tm.IsZero() {
			continue // Go's NaT
		}
		c := timeCase{tm, randType()}
		times = append(times, c)
		reqTimes = append(reqTimes, []any{sec, nsec, name(c.dt)})
	}
	for len(counts) < 3000 {
		var v int64
		switch rng.Intn(4) {
		case 0:
			v = rng.Int63n(2e6) - 1e6
		case 1:
			v = rng.Int63n(2e12) - 1e12
		case 2:
			v = rng.Int63() - rng.Int63()
		default:
			v = []int64{math.MaxInt64, -math.MaxInt64}[rng.Intn(2)] - rng.Int63n(1000)*int64(rng.Intn(3)-1)
		}
		c := countCase{v, randType()}
		if c.dt.Unit == "Y" || c.dt.Unit == "M" {
			// Within 10 billion years, which NumPy converts to seconds
			// correctly (see op_datetimes).
			c.count %= 1e10 / int64(c.dt.ScaleFactor)
		}
		if c.count == math.MinInt64 {
			continue
		}
		counts = append(counts, c)
		reqCounts = append(reqCounts, []any{c.count, name(c.dt)})
	}
	var res struct {
		Counts []json.RawMessage `json:"counts"`
		Times  []json.RawMessage `json:"times"`
	}
	if err := o.call("datetimes", map[string]any{"times": reqTimes, "counts": reqCounts}, &res); err != nil {
		t.Fatal(err)
	}
	overflows := 0
	for i, c := range times {
		label := fmt.Sprintf("%s in %s", c.t.Format(time.RFC3339Nano), name(c.dt))
		n, err := zarr.FromValues([]uint64{1}, c.dt, []time.Time{c.t})
		var got int64
		if err == nil {
			v, _ := n.Values()
			got = v.([]int64)[0]
		}
		switch w := string(res.Counts[i]); {
		case w == "null": // checked against the exact count
			overflows++
			exact := new(big.Rat).SetFrac(new(big.Int).Add(new(big.Int).Mul(big.NewInt(c.t.Unix()), big.NewInt(1e9)), big.NewInt(int64(c.t.Nanosecond()))), big.NewInt(1))
			exact.Quo(exact, new(big.Rat).Mul(unitNanos(c.dt.Unit), new(big.Rat).SetInt64(int64(c.dt.ScaleFactor))))
			want := new(big.Int).Div(exact.Num(), exact.Denom()) // rounded down
			switch {
			case want.IsInt64() && want.Int64() != math.MinInt64 && err != nil:
				t.Errorf("%s: go %v, exactly %s", label, err, want)
			case want.IsInt64() && want.Int64() != math.MinInt64 && got != want.Int64():
				t.Errorf("%s: go %d, exactly %s", label, got, want)
			case !(want.IsInt64() && want.Int64() != math.MinInt64) && err == nil:
				t.Errorf("%s: go %d, exactly %s, beyond int64 or NaT", label, got, want)
			}
		case w == `"NaT"`:
			if err == nil {
				t.Errorf("%s: go %d, numpy NaT", label, got)
			}
		case err != nil:
			t.Errorf("%s: go %v, numpy %s", label, err, w)
		case fmt.Sprint(got) != w:
			t.Errorf("%s: go %d, numpy %s", label, got, w)
		}
	}
	for i, c := range counts {
		label := fmt.Sprintf("%d %s", c.count, name(c.dt))
		n, err := zarr.FromValues([]uint64{1}, c.dt, []int64{c.count})
		if err != nil {
			t.Fatal(err)
		}
		got, err := n.Times()
		var pair []json.RawMessage // [unit, count] or null
		var unit string
		var v int64
		if json.Unmarshal(res.Times[i], &pair) != nil || len(pair) != 2 || json.Unmarshal(pair[0], &unit) != nil || json.Unmarshal(pair[1], &v) != nil {
			// Checked against the exact time, in nanoseconds rounded down.
			overflows++
			exact := new(big.Rat).Mul(unitNanos(c.dt.Unit), new(big.Rat).SetInt64(c.count))
			exact.Mul(exact, new(big.Rat).SetInt64(int64(c.dt.ScaleFactor)))
			ns := new(big.Int).Div(exact.Num(), exact.Denom())
			sec, nsec := new(big.Int).DivMod(ns, big.NewInt(1e9), new(big.Int))
			inRange := sec.CmpAbs(big.NewInt(1<<62)) <= 0
			switch {
			case inRange && err != nil:
				t.Errorf("%s: go %v, exactly %s ns", label, err, ns)
			case inRange && !got[0].Equal(time.Unix(sec.Int64(), nsec.Int64())):
				t.Errorf("%s: go %v, exactly %s ns", label, got[0], ns)
			case !inRange && err == nil:
				t.Errorf("%s: go %v, exactly %s ns, beyond the times Go converts", label, got[0], ns)
			}
			continue
		}
		switch {
		case unit == "s" && (v > 1<<62 || v < -(1<<62)):
			if err == nil {
				t.Errorf("%s: go %v, beyond the times Go converts (numpy %d s)", label, got[0], v)
			}
		case err != nil:
			t.Errorf("%s: go %v, numpy %d %s", label, err, v, unit)
		case unit == "ns" && !got[0].Equal(time.Unix(0, v)):
			t.Errorf("%s: go %v, numpy %v", label, got[0], time.Unix(0, v).UTC())
		case unit == "s" && got[0].Unix() != v:
			t.Errorf("%s: go %v, numpy %d s", label, got[0], v)
		}
	}
	t.Logf("%d times and %d counts; NumPy overflowed on %d", len(times), len(counts), overflows)
}

// unitNanos is a unit's length in nanoseconds (not for years and months).
func unitNanos(unit string) *big.Rat {
	switch unit {
	case "W":
		return big.NewRat(7*86400e9, 1)
	case "D":
		return big.NewRat(86400e9, 1)
	case "h":
		return big.NewRat(3600e9, 1)
	case "m":
		return big.NewRat(60e9, 1)
	case "s":
		return big.NewRat(1e9, 1)
	case "ms":
		return big.NewRat(1e6, 1)
	case "us":
		return big.NewRat(1e3, 1)
	case "ns":
		return big.NewRat(1, 1)
	case "ps":
		return big.NewRat(1, 1e3)
	case "fs":
		return big.NewRat(1, 1e6)
	case "as":
		return big.NewRat(1, 1e9)
	}
	panic("unitNanos: " + unit)
}

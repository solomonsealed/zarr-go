package zarr

import (
	"math/rand"
	"slices"
	"testing"
)

// walk visits the positions of a projection in C order, whatever runs it makes
// of them: when a write repeats a position, the last value has to win.
func TestWalkOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(135))
	lists, merged := 0, 0
	for range 20_000 {
		nd := rng.Intn(5)
		p, chunk, count := make(orthoProj, nd), make([]uint64, nd), make([]uint64, nd)
		for d := range p {
			chunk[d] = 1 + uint64(rng.Intn(6))
			q := &p[d]
			switch rng.Intn(4) {
			case 0: // a list, which can repeat positions
				for i := range rng.Intn(4) {
					q.in, q.outp = append(q.in, uint64(rng.Intn(int(chunk[d])))), append(q.outp, uint64(i))
				}
				if q.in == nil {
					q.in, q.outp = []uint64{}, []uint64{}
				}
				lists++
			case 1: // some of it
				q.start, q.step = uint64(rng.Intn(int(chunk[d]))), 1+uint64(rng.Intn(3))
				q.n = 1 + uint64(rng.Intn(int((chunk[d]-1-q.start)/q.step+1)))
			default: // all of it
				q.step, q.n = 1, chunk[d]
			}
			if q.in == nil {
				q.out = uint64(rng.Intn(3))
			}
			count[d] = q.out + q.len() + uint64(rng.Intn(2))
		}
		out := stridesOf(count)
		for d := range out {
			if rng.Intn(10) == 0 {
				out[d] = 0 // one value for a whole dimension
			}
		}
		// Every position in turn.
		want := [][2]uint64{{0, 0}}
		for d, st := range stridesOf(chunk) {
			var next [][2]uint64
			for _, at := range want {
				for i := range p[d].len() {
					c, o := p[d].at(i)
					next = append(next, [2]uint64{at[0] + c*st, at[1] + o*out[d]})
				}
			}
			want = next
		}
		var got [][2]uint64
		runs := 0
		p.walk(chunk, out, func(c, cstep, o, ostep, n uint64) {
			runs++
			for k := range n {
				got = append(got, [2]uint64{c + k*cstep, o + k*ostep})
			}
		})
		if !slices.Equal(got, want) {
			t.Fatalf("%+v of a chunk %v, output strides %v: %v, want %v", p, chunk, out, got, want)
		}
		if nd > 1 && runs == 1 && len(want) > int(p[nd-1].len()) {
			merged++
		}
	}
	if lists < 1000 || merged < 1000 {
		t.Errorf("only %d lists and %d merged dimensions", lists, merged)
	}
}

// Images with their bands last are copied in rows, not pixel by pixel, and a
// chunk that fits the output in one run.
func TestWalkRuns(t *testing.T) {
	const side, bands = 64, 3
	all := func(n uint64) dimProj { return dimProj{step: 1, n: n} }
	one := dimProj{start: 1, step: 1, n: 1}
	for _, c := range []struct {
		name string
		p    orthoProj
		out  []uint64 // the shape of the output
		runs int
	}{
		{"a chunk beside another", orthoProj{all(side), all(side), all(bands)}, []uint64{side, 2 * side, bands}, side},
		{"one band", orthoProj{all(side), all(side), one}, []uint64{side, 2 * side, 1}, side},
		{"the whole output", orthoProj{all(side), all(side), all(bands)}, []uint64{side, side, bands}, 1},
		{"one band of one column", orthoProj{all(side), one, one}, []uint64{side, 1, 1}, 1},
	} {
		runs := 0
		c.p.walk([]uint64{side, side, bands}, stridesOf(c.out), func(_, _, _, _, _ uint64) { runs++ })
		if runs != c.runs {
			t.Errorf("%s: %d runs, want %d", c.name, runs, c.runs)
		}
	}
}

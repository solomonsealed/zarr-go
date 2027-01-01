package zarr

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The filters load, compute and store blocks of elements. Here is what they do,
// one element at a time and with the type looked at for each.

// roundedOp rounds the result of an operation on elements of a float type as
// NumPy does, which computes with float32 in place of narrower types.
func roundedOp(dt DataType, f float64) float64 {
	if dt.Size < 8 {
		f = float64(float32(f))
	}
	return roundTo(dt, f)
}

func plainDelta(a *NDArray, from, to DataType, encode bool) *NDArray {
	first, tmp := true, make([]byte, from.Size)
	var prev numeric
	sum, acc, ints := sumType(from, to), 0.0, uint64(0)
	return mapArray(a, from, to, a.Shape, func(v numeric) numeric {
		switch {
		case encode:
			d := v
			switch {
			case first:
			case v.isFloat:
				d.f = roundedOp(from, v.f-prev.f)
			default:
				d.i, d.u = v.i-prev.i, v.u-prev.u
			}
			first, prev = false, v
			writeNumeric(from, tmp, d)
			return readNumeric(from, tmp)
		case sum.Kind != KindFloat:
			ints += v.bits()
			return numeric{i: int64(ints), u: ints, unsigned: to.Kind == KindUint}
		case first:
			acc = v.float()
		case math.IsNaN(acc): // the first NaN stays, as a quiet one
			acc = math.Float64frombits(math.Float64bits(acc) | 1<<51)
		default:
			acc = roundedOp(sum, acc+v.float())
		}
		first = false
		return numeric{isFloat: true, f: acc}
	})
}

// plainScale is scale_offset with big numbers for integers.
func plainScale(a *NDArray, dt DataType, off, scale numeric, encode bool) (*NDArray, bool) {
	ok := true
	num := func(n numeric) *big.Int {
		if n.unsigned {
			return new(big.Int).SetUint64(n.u)
		}
		return big.NewInt(n.i)
	}
	lo, hi := intBounds(dt)
	out := mapArray(a, dt, dt, a.Shape, func(v numeric) numeric {
		switch {
		case v.isFloat && encode:
			return numeric{isFloat: true, f: roundedOp(dt, roundedOp(dt, v.f-off.f)*scale.f)}
		case v.isFloat:
			return numeric{isFloat: true, f: roundedOp(dt, roundedOp(dt, v.f/scale.f)+off.f)}
		}
		x, rest := num(v), new(big.Int)
		if encode {
			x.Mul(x.Sub(x, num(off)), num(scale))
		} else {
			x.QuoRem(x, num(scale), rest)
			x.Add(x, num(off))
		}
		if rest.Sign() != 0 || x.Cmp(big.NewInt(lo)) < 0 || x.Cmp(new(big.Int).SetUint64(hi)) > 0 {
			ok = false
			return numeric{}
		}
		if x.Sign() < 0 {
			return numeric{i: x.Int64()}
		}
		return numeric{unsigned: true, u: x.Uint64()}
	})
	return out, ok
}

func plainCast(a *NDArray, from, to DataType, mode roundingMode, outOfRange string) (*NDArray, bool) {
	out := &NDArray{Shape: a.Shape, DataType: to, Data: make([]byte, elementCount(a)*to.Size)}
	for i := range elementCount(a) {
		if castOne(out.Data[i*to.Size:(i+1)*to.Size], readNumeric(from, a.Data[i*from.Size:]), to, mode, outOfRange) != nil {
			return nil, false
		}
	}
	return out, true
}

// filterChunk returns elements of any bits, or numbers of which a few are NaN,
// infinite, or at the limits of integer types. Some chunks hold signaling NaNs,
// which an operation makes quiet.
func filterChunk(r *rand.Rand, dt DataType, n int) *NDArray {
	a := &NDArray{Shape: []uint64{uint64(n)}, DataType: dt, Data: make([]byte, n*dt.Size)}
	special := []float64{math.NaN(), -math.NaN(), math.Inf(1), math.Inf(-1), 0.5, -2.5, 127, 128, -129, 255, 256, 32768, 65520, 1 << 31, -1 << 31, 1 << 63, 1.9e19, 3.5e38, 1e-46}
	signaling := map[string]uint64{"float16": 0x7c01, "float32": 0x7f800001, "float64": 0x7ff0000000000001}[dt.Name]
	anyBits, odd := r.IntN(3) == 0, r.IntN(4) == 0
	for i := range n {
		b := a.Data[i*dt.Size : (i+1)*dt.Size]
		if odd && signaling != 0 && (r.IntN(n) == 0 || i == 0 && r.IntN(2) == 0) {
			putUint(b, signaling)
			continue
		}
		if anyBits {
			putUint(b, r.Uint64()&(1<<intBitsOf(dt)-1))
			continue
		}
		v := math.Round(r.NormFloat64()*3000) / 10
		if r.IntN(40) == 0 {
			v = special[r.IntN(len(special))]
		}
		writeNumeric(dt, b, numeric{isFloat: true, f: v})
	}
	return a
}

func TestFilterBlocks(t *testing.T) {
	ctx := context.Background()
	r := rand.New(rand.NewPCG(156, 0))
	types := []string{"int2", "int8", "int16", "int32", "int64", "uint4", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64", "bfloat16", "float8_e5m2"}
	pick := func(of []string) DataType { return MustDataType(of[r.IntN(len(of))]) }
	compared := map[string]int{}
	compare := func(what string, got *NDArray, err error, want *NDArray, ok bool) {
		t.Helper()
		if (err == nil) != ok {
			t.Fatalf("%s: error %v, want one: %v", what, err, !ok)
		}
		if ok && !bytes.Equal(got.Data, want.Data) {
			for i := range elementCount(got) {
				if size := got.DataType.Size; !bytes.Equal(got.Data[i*size:(i+1)*size], want.Data[i*size:(i+1)*size]) {
					t.Fatalf("%s: element %d is %x, want %x", what, i, got.Data[i*size:(i+1)*size], want.Data[i*size:(i+1)*size])
				}
			}
		}
		if ok {
			compared[what[:5]]++
		}
	}
	for range 1500 {
		n := []int{0, 1, 300, filterBlock - 1, filterBlock, filterBlock + 1, 2*filterBlock + 9}[r.IntN(7)]
		// numcodecs knows only some of the types.
		from, to := pick(types[1:13]), pick(types[1:13])
		spec := ChunkSpec{Shape: []uint64{uint64(n)}, DataType: from}
		if from.Name != "uint4" && to.Name != "uint4" {
			v, err := NewCodec(CodecJSON("numcodecs.delta", fmt.Sprintf(`{"dtype":%q,"astype":%q}`, from.Name, to.Name)), spec)
			must(t, err)
			f := v.(*numcodecsFilter)
			for _, encode := range []bool{true, false} {
				if encode {
					in := filterChunk(r, from, n)
					compare(fmt.Sprintf("delta of %s as %s", from.Name, to.Name), f.encode(in, from, to), nil, plainDelta(in, from, to, true), true)
				} else {
					in := filterChunk(r, to, n)
					compare(fmt.Sprintf("delta sum of %s as %s", to.Name, from.Name), f.decode(in, to, from), nil, plainDelta(in, to, from, false), true)
				}
			}
		}

		dt := pick(types)
		spec.DataType = dt
		off, scale := json.RawMessage(fmt.Sprint(r.IntN(4)-1)), json.RawMessage(fmt.Sprint(1+r.IntN(3)))
		if dt.Kind == KindFloat {
			off, scale = json.RawMessage(fmt.Sprint(r.NormFloat64()*100)), json.RawMessage(fmt.Sprint(0.01+r.Float64()*3))
		}
		if s, err := newScaleOffset(off, scale, dt); err == nil {
			for _, encode := range []bool{true, false} {
				in := filterChunk(r, dt, n)
				if dt.Kind != KindFloat && r.IntN(3) > 0 { // numbers that stay in range
					for i := range n {
						writeNumeric(dt, in.Data[i*dt.Size:], numeric{i: int64(r.IntN(3)) * 6 % 7, unsigned: false})
					}
				}
				got, err := s.apply(in, dt, encode)
				want, ok := plainScale(in, dt, s.offset, s.scale, encode)
				compare(fmt.Sprintf("scale_offset of %s, offset %s, scale %s, encode %v", dt.Name, off, scale, encode), got, err, want, ok)
			}
		}

		to = pick(types)
		c := &castValue{to: to, rounding: roundingMode(r.IntN(5)), outOfRange: []string{"", "clamp", "wrap"}[r.IntN(3)]}
		in := filterChunk(r, dt, n)
		got, err := c.Encode(ctx, in, spec)
		want, ok := plainCast(in, dt, to, c.rounding, c.outOfRange)
		compare(fmt.Sprintf("cast_value of %s to %s, rounding %v, %q", dt.Name, to.Name, c.rounding, c.outOfRange), got, err, want, ok)
	}
	for _, what := range []string{"delta", "scale", "cast_"} {
		if compared[what] < 700 {
			t.Errorf("only %d chunks of %s were compared", compared[what], what)
		}
	}
}

// No filter allocates for each element.
func TestFilterAllocations(t *testing.T) {
	const n = 1 << 16
	r := rand.New(rand.NewPCG(156, 1))
	for _, c := range []struct {
		dtype string
		spec  CodecSpec
	}{
		{"float32", CodecJSON("numcodecs.delta", `{"dtype":"<f4"}`)},
		{"int32", CodecJSON("numcodecs.delta", `{"dtype":"<i4","astype":"<i2"}`)},
		{"float32", CodecJSON("numcodecs.fixedscaleoffset", `{"offset":250,"scale":100,"dtype":"<f4","astype":"<i2"}`)},
		{"int32", CodecJSON("numcodecs.fixedscaleoffset", `{"offset":250,"scale":2,"dtype":"<i4"}`)},
		{"float32", CodecJSON("numcodecs.quantize", `{"digits":2,"dtype":"<f4"}`)},
		{"float64", CodecJSON("numcodecs.astype", `{"encode_dtype":"<f4","decode_dtype":"<f8"}`)},
		{"float32", ScaleOffset(250, 100)},
		{"int32", ScaleOffset(100, 1)},
		{"float32", CastValue("int16", "nearest-even", "clamp")},
	} {
		dt := MustDataType(c.dtype)
		spec := ChunkSpec{Shape: []uint64{n}, DataType: dt}
		v, err := NewCodec(c.spec, spec)
		must(t, err)
		in := &NDArray{Shape: spec.Shape, DataType: dt, Data: make([]byte, n*dt.Size)}
		for i := range n {
			writeNumeric(dt, in.Data[i*dt.Size:], numeric{isFloat: true, f: float64(200 + r.IntN(100))})
		}
		codec := v.(ArrayToArrayCodec)
		allocs := testing.AllocsPerRun(2, func() {
			enc, err := codec.Encode(context.Background(), in, spec)
			must(t, err)
			_, err = codec.Decode(context.Background(), enc, spec)
			must(t, err)
		})
		if allocs > 100 {
			t.Errorf("%s %s of %s: %v allocations for %d elements", c.spec.Name, c.spec.Configuration, c.dtype, allocs, n)
		}
	}
}

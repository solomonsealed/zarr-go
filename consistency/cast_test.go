package consistency

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// TestCastValue compares the cast_value codec with cast-value-rs, which
// zarr-python's cast_value codec runs, value by value: every pair of the
// types both support, every rounding mode and out_of_range rule, on range
// limits, halfway points, integers beyond 2^53 and special values. Both
// must refuse the same values.
func TestCastValue(t *testing.T) {
	o := pythonOracle(t)
	ctx := context.Background()
	rng := rand.New(rand.NewSource(5))
	srcs := []string{"int8", "uint8", "int32", "int64", "uint64", "float16", "float32", "float64"}
	dsts := []string{"int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "float32", "float64"}
	modes := []string{"nearest-even", "towards-zero", "towards-positive", "towards-negative", "nearest-away"}
	total, refused, viaFloat32 := 0, 0, 0
	for _, src := range srcs {
		dt := zarr.MustDataType(src)
		vals := castValues(t, rng, dt)
		for _, dst := range dsts {
			if dst == src {
				continue
			}
			for _, mode := range modes {
				for _, oor := range []string{"", "clamp", "wrap"} {
					if oor == "wrap" && zarr.MustDataType(dst).Kind == zarr.KindFloat {
						continue
					}
					req := map[string]any{"src": src, "dst": dst, "rounding": mode, "values": base64.StdEncoding.EncodeToString(vals.Data)}
					cfg := map[string]any{"data_type": dst, "rounding": mode}
					if oor != "" {
						req["out_of_range"], cfg["out_of_range"] = oor, oor
					}
					var want []*string
					if err := o.call("cast_value", req, &want); err != nil {
						t.Fatal(err)
					}
					got := goCasts(t, ctx, vals, cfg)
					name := fmt.Sprintf("%s->%s %s %s", src, dst, mode, oor)
					for i, w := range want {
						in := vals.Data[i*dt.Size : (i+1)*dt.Size]
						switch {
						case w == nil && got[i] != nil:
							t.Errorf("%s: % x: go % x, cast-value-rs refuses", name, in, got[i])
						case w != nil && got[i] == nil:
							t.Errorf("%s: % x: go refuses, cast-value-rs %s", name, in, *w)
						case w != nil && base64.StdEncoding.EncodeToString(got[i]) != *w:
							wb, _ := base64.StdEncoding.DecodeString(*w)
							if roundedViaFloat32(src, dst, mode, in, wb) {
								viaFloat32++
								continue
							}
							t.Errorf("%s: % x: go % x, cast-value-rs % x", name, in, got[i], wb)
						}
						if w == nil {
							refused++
						}
					}
					total += len(want)
				}
			}
		}
	}
	t.Logf("%d casts compared, %d refused by both", total, refused)
	if viaFloat32 > 0 {
		t.Logf("cast-value-rs rounded %d float64 to float16 casts twice, through float32 (x86_64; see README)", viaFloat32)
	}
}

// roundedViaFloat32 reports whether want is what cast-value-rs gives on
// x86_64 for a float64 cast to float16 with nearest-even or nearest-away
// rounding: the value rounded to float32 and then to float16, because the
// half crate's F16C path converts f64 with "f as f32" first (nearest-away
// starts from that result and changes it only on an exact tie). Go rounds
// once, as the spec requires and as cast-value-rs does on arm64.
func roundedViaFloat32(src, dst, mode string, in, want []byte) bool {
	if src != "float64" || dst != "float16" || mode != "nearest-even" && mode != "nearest-away" {
		return false
	}
	v := math.Float64frombits(binary.LittleEndian.Uint64(in))
	twice, err := zarr.FromValues([]uint64{1}, zarr.MustDataType("float16"), []float64{float64(float32(v))})
	return err == nil && bytes.Equal(twice.Data, want)
}

// castValues returns values of dt that exercise casts: range limits of
// every target type, integers that float64 cannot hold, float halfway
// points and overflow, special values and random ones.
func castValues(t *testing.T, rng *rand.Rand, dt zarr.DataType) *zarr.NDArray {
	t.Helper()
	var data []byte
	add := func(v *zarr.NDArray, err error) {
		if err == nil {
			data = append(data, v.Data...)
		}
	}
	one := []uint64{1}
	switch dt.Kind {
	case zarr.KindInt, zarr.KindUint:
		ints := []int64{0, 1, 2, 3, 127, 128, 255, 256, 32767, 32768, 65504, 65520, 65536, 70000, 1<<24 + 1, 1<<24 + 3,
			1 << 31, 1 << 32, 1<<53 + 1, 1<<53 + 2, 1<<53 + 3, 1<<62 + 1<<39 + 1, 1<<60 + 1<<36, 1<<60 + 1<<36 + 1,
			1<<63 - 1024, 1<<63 - 512, 1<<63 - 513, math.MaxInt64}
		for i := 0; i < 20; i++ {
			ints = append(ints, int64(rng.Uint64()))
		}
		for _, v := range ints {
			add(zarr.FromValues(one, dt, []int64{v}))
			add(zarr.FromValues(one, dt, []int64{-v}))
		}
		add(zarr.FromValues(one, dt, []int64{math.MinInt64}))
		for _, v := range []uint64{1<<64 - 1<<11, 1<<64 - 1<<10, 1<<64 - 1025, 1 << 63, 1<<63 + 1<<11 + 1, math.MaxUint64} {
			add(zarr.FromValues(one, dt, []uint64{v}))
		}
		// FromValues refuses values dt cannot hold, and add drops them.
	default:
		floats := []float64{0, math.Copysign(0, -1), 0.5, 1.5, 2.5, -2.5, 0.49999999999999994, math.Inf(1), math.Inf(-1), math.NaN(),
			1e39, -1e39, math.MaxFloat32, math.Nextafter(math.MaxFloat32, math.Inf(1)), 0x1p128 - 0x1p103,
			math.Nextafter(0x1p128-0x1p103, 0), 0x1p128, 65504, 65519, 65520, 65536, 70000, 0x1p63, 0x1p63 - 1024, 0x1p64,
			-0x1p63, -0x1p63 - 2048, 1e300, 3e9, 1 + 0x1p-11 + 0x1p-40, 0x1p-30, 0x1p-25, 1e-8, 127.5, 128, -128.5, -129,
			255.5, 256, 0x1p31, 0x1p31 - 0.5, 0x1p32, 0x1p53 + 2, 0x1p63 + 2048, 0x1p64 - 2048, 4294967295.5, 1.5 * 0x1p-24}
		for i := 0; i < 20; i++ {
			floats = append(floats, rng.NormFloat64()*math.Pow(10, float64(rng.Intn(9)-3)))
		}
		for _, v := range floats {
			add(zarr.FromValues(one, dt, []float64{v}))
		}
	}
	n := len(data) / dt.Size
	if n == 0 {
		t.Fatalf("no values of %s", dt.Name)
	}
	return &zarr.NDArray{Shape: []uint64{uint64(n)}, DataType: dt, Data: data}
}

// goCasts encodes each value through an array whose only filter is the
// cast_value codec, one chunk per value; nil where Go refuses it.
func goCasts(t *testing.T, ctx context.Context, vals *zarr.NDArray, cfg map[string]any) [][]byte {
	t.Helper()
	raw, _ := json.Marshal(cfg)
	n := vals.Shape[0]
	s := zarr.NewMemoryStore()
	a, err := zarr.CreateArray(ctx, s, "a", zarr.ArraySpec{Shape: []uint64{n}, ChunkShape: []uint64{1}, DataType: vals.DataType.Name,
		Filters: []zarr.CodecSpec{{Name: "cast_value", Configuration: raw}}, Compressors: []zarr.CodecSpec{}},
		&zarr.CreateOptions{Options: zarr.Options{WriteEmptyChunks: true}})
	if err != nil {
		t.Fatal(err)
	}
	size := vals.DataType.Size
	out := make([][]byte, n)
	for i := range n {
		v := &zarr.NDArray{Shape: []uint64{1}, DataType: vals.DataType, Data: vals.Data[int(i)*size : int(i+1)*size]}
		if a.Set(ctx, v, zarr.Slice(int64(i), int64(i+1))) != nil {
			continue
		}
		b, ok, err := s.Get(ctx, fmt.Sprintf("a/c/%d", i), zarr.ByteRange{})
		if err != nil || !ok {
			t.Fatalf("chunk %d: %v %v", i, ok, err)
		}
		out[i] = bytes.Clone(b)
	}
	return out
}

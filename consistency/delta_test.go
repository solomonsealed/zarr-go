package consistency

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"math/rand"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// TestDeltaFirstNumber compares which first numbers of a chunk delta refuses
// (#125), for every pair of number types, on castValues. numcodecs refuses
// those that do not fit a signed integer astype. Go has to refuse no others, and
// the same ones except unsigned numbers that wrap around and back.
func TestDeltaFirstNumber(t *testing.T) {
	o := pythonOracle(t)
	ctx := context.Background()
	rng := rand.New(rand.NewSource(6))
	types := []string{"int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "float32", "float64"}
	total, refused, wrapped := 0, 0, 0
	for _, dtype := range types {
		dt := zarr.MustDataType(dtype)
		vals := castValues(t, rng, dt)
		spec := zarr.ChunkSpec{Shape: []uint64{1}, DataType: dt}
		for _, astype := range types {
			c, err := zarr.NewCodec(zarr.Codec("numcodecs.delta", map[string]any{"dtype": dtype, "astype": astype}), spec)
			if err != nil {
				t.Fatal(err)
			}
			delta := c.(zarr.ArrayToArrayCodec)
			filter := map[string]any{"id": "delta", "dtype": dtype, "astype": astype}
			for i := range int(vals.Shape[0]) {
				in := vals.Data[i*dt.Size : (i+1)*dt.Size]
				total++
				var want string
				pyErr := o.call("codec_encode", map[string]any{"codec": filter, "data": base64.StdEncoding.EncodeToString(in)}, &want)
				if e := (*pyError)(nil); pyErr != nil && !(errors.As(pyErr, &e) && (e.Type == "OverflowError" || e.Type == "ValueError")) {
					t.Fatalf("%s to %s: % x: %v", dtype, astype, in, pyErr)
				}
				got, goErr := delta.Encode(ctx, &zarr.NDArray{Shape: spec.Shape, DataType: dt, Data: in}, spec)
				switch {
				case pyErr != nil && goErr != nil:
					refused++
				case goErr != nil:
					t.Errorf("%s to %s: % x: only Go refuses it: %v", dtype, astype, in, goErr)
				case pyErr != nil && dt.Kind != zarr.KindUint:
					t.Errorf("%s to %s: % x: Go writes % x, numcodecs: %v", dtype, astype, in, got.Data, pyErr)
				case pyErr != nil:
					wrapped++
					back, err := delta.Decode(ctx, got, spec)
					if err != nil || !bytes.Equal(back.Data, in) {
						t.Errorf("%s to %s: % x: Go reads its own % x as % x (%v)", dtype, astype, in, got.Data, back.Data, err)
					}
					// NumPy adds uint64 and signed integers in float64.
					if dt.Size == 8 {
						continue
					}
					var read string
					err = o.call("codec_decode", map[string]any{"codec": filter, "data": base64.StdEncoding.EncodeToString(got.Data)}, &read)
					if err != nil || read != base64.StdEncoding.EncodeToString(in) {
						t.Errorf("%s to %s: % x: numcodecs reads Go's % x as %s (%v)", dtype, astype, in, got.Data, read, err)
					}
				}
			}
		}
	}
	t.Logf("%d first numbers compared, %d refused by both, %d unsigned ones that wrap around and back refused by numcodecs only", total, refused, wrapped)
}

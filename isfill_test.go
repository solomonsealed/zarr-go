package zarr

import (
	"math/rand"
	"testing"
)

// Whether a chunk holds only the fill value is what comparing each element with
// it says, for every data type: NaNs of other bits, negative zeros and structs
// have rules of their own.
func TestIsFill(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	types := append([]DataType{{Name: "struct", Kind: KindStruct, Size: 5, Fields: []StructField{
		{Name: "a", Type: MustDataType("uint8")}, {Name: "b", Type: MustDataType("float32"), Offset: 1}}}}, numberTypes...)
	full := 0
	for _, dt := range types {
		part := 1 // the size of a number, to make zeros, infinities and NaNs
		if dt.Kind != KindStruct {
			part = dt.componentSize()
		}
		for range 300 {
			fill := make([]byte, dt.Size)
			randomNumbers(rng, fill, part)
			n := rng.Intn(20)
			a := &NDArray{Shape: []uint64{uint64(n)}, DataType: dt}
			for range n {
				a.Data = append(a.Data, fill...)
			}
			if n > 0 && rng.Intn(2) == 0 {
				i := rng.Intn(n)
				randomNumbers(rng, a.Data[i*dt.Size:(i+1)*dt.Size], part)
			}
			want, equal := true, elementEqual(dt, fill)
			for i := range n {
				want = want && equal(a.Data[i*dt.Size:(i+1)*dt.Size])
			}
			if got := isFill(a, fillValue{fixed: fill}); got != want {
				t.Fatalf("%s, fill value %x, %x: %v, want %v", dt.Name, fill, a.Data, got, want)
			}
			if want && n > 1 {
				full++
			}
		}
	}
	if full < 1000 {
		t.Errorf("only %d chunks held the fill value", full)
	}
}

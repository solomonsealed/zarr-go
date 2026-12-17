package zarr_test

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"
	"testing"
	"time"

	zarr "github.com/solomonsealed/zarr-go"
)

// Example is the README's quick start; TestReadmeQuickStart keeps the two
// the same.
func Example() {
	ctx := context.Background()
	// Or zarr.NewLocalStore("data.zarr"), httpstore.NewS3(cfg, nil), ...;
	// httpstore.New(url, nil) can only read.
	store := zarr.NewMemoryStore()

	arr, err := zarr.CreateArray(ctx, store, "temperature", zarr.ArraySpec{
		Shape:          []uint64{365, 4, 6},
		ChunkShape:     []uint64{1, 2, 3},
		ShardShape:     []uint64{30, 4, 6}, // optional
		DataType:       "float32",
		FillValue:      "NaN",
		DimensionNames: []string{"time", "lat", "lon"},
		Attributes:     map[string]any{"units": "K"},
	}, nil)
	if err != nil {
		log.Fatal(err)
	}

	// Write day 10 as a region (see FromSlice and FromValues).
	vals := make([]float32, 4*6)
	for i := range vals {
		vals[i] = float32(i)
	}
	day, err := zarr.FromSlice([]uint64{1, 4, 6}, vals)
	if err != nil {
		log.Fatal(err)
	}
	if err := arr.Write(ctx, []uint64{10, 0, 0}, day); err != nil {
		log.Fatal(err)
	}

	// Read every other latitude of day 10, and longitudes 5 and 0.
	sub, err := arr.Get(ctx, zarr.Index(10), zarr.SliceStep(0, zarr.End, 2), zarr.Indices(5, 0))
	if err != nil {
		log.Fatal(err)
	}
	v, _ := sub.Values() // []float32
	fmt.Println(sub.Shape, v)

	// Or read a region straight into a Go slice (and write one with
	// WriteFrom). Day 11 was never written, so it holds the fill value.
	temps := make([]float32, 2*6)
	if err := zarr.ReadInto(ctx, arr, []uint64{10, 3, 0}, []uint64{2, 1, 6}, temps); err != nil {
		log.Fatal(err)
	}
	fmt.Println(temps)

	// Open an existing array or group (format 2 or 3).
	arr, err = zarr.OpenArray(ctx, store, "temperature", nil)
	if err != nil {
		log.Fatal(err)
	}
	root, err := zarr.OpenGroup(ctx, store, "", nil)
	if err != nil {
		log.Fatal(err)
	}
	names, err := root.MemberNames(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(arr.Shape(), arr.Attributes()["units"], names)
	// Output:
	// [2 2] [5 0 17 12]
	// [18 19 20 21 22 23 NaN NaN NaN NaN NaN NaN]
	// [365 4 6] K [temperature]
}

// TestReadmeQuickStart checks that the README's quick start is Example's
// body, so that it compiles and prints what it says.
func TestReadmeQuickStart(t *testing.T) {
	readme, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatal(err)
	}
	_, block, _ := strings.Cut(string(readme), "## Quick start\n\n```go\n")
	block, _, ok := strings.Cut(block, "```\n")
	if !ok {
		t.Fatal("README.md has no Go block under Quick start")
	}
	src, err := os.ReadFile("example_test.go")
	if err != nil {
		t.Fatal(err)
	}
	_, body, _ := strings.Cut(string(src), "\nfunc Example() {\n")
	body, _, ok = strings.Cut(body, "\n}\n")
	if !ok {
		t.Fatal("example_test.go has no func Example")
	}
	var want []string
	for line := range strings.Lines(body + "\n") {
		want = append(want, strings.TrimPrefix(line, "\t"))
	}
	got := strings.SplitAfter(block, "\n")
	for i := range max(len(got), len(want)) {
		var g, w string
		if i < len(got) {
			g = got[i]
		}
		if i < len(want) {
			w = want[i]
		}
		if g != w {
			t.Fatalf("README.md's quick start differs from Example at its line %d:\n got %q\nwant %q", i+1, g, w)
		}
	}
}

func ExampleArray_GetCoordinates() {
	ctx := context.Background()
	arr, _ := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "a", zarr.ArraySpec{Shape: []uint64{3, 3}, DataType: "int16"}, nil)
	d, _ := zarr.FromSlice([]uint64{3, 3}, []int16{0, 1, 2, 3, 4, 5, 6, 7, 8})
	arr.Set(ctx, d)

	// Points (0, 2), (2, 0) and (-1, -1).
	pts, _ := arr.GetCoordinates(ctx, []int64{0, 2, -1}, []int64{2, 0, -1})
	v, _ := pts.Values()
	fmt.Println(v)
	// Output: [2 6 8]
}

func ExampleArray_Set_sharded() {
	ctx := context.Background()
	// 8x8 chunks stored in 64x64 shards. Writing one element re-encodes
	// only the inner chunk holding it.
	arr, _ := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "a", zarr.ArraySpec{
		Shape: []uint64{128, 128}, ChunkShape: []uint64{8, 8}, ShardShape: []uint64{64, 64}, DataType: "uint8",
	}, nil)
	one, _ := zarr.FromSlice([]uint64{}, []uint8{42})
	arr.Set(ctx, one, zarr.Index(70), zarr.Index(3))
	got, _ := arr.Get(ctx, zarr.Slice(69, 72), zarr.Index(3))
	v, _ := got.Values()
	fmt.Println(arr.Chunks(), arr.Shards(), v)
	// Output: [8 8] [64 64] [0 42 0]
}

func ExampleReadInto() {
	ctx := context.Background()
	arr, _ := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "temperature", zarr.ArraySpec{
		Shape: []uint64{2, 3, 4}, ChunkShape: []uint64{1, 2, 2}, DataType: "float32", FillValue: "NaN",
	}, nil)

	// Write day 0 from a Go slice, in C (row-major) order.
	day := []float32{10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33}
	if err := zarr.WriteFrom(ctx, arr, []uint64{0, 0, 0}, []uint64{1, 3, 4}, day); err != nil {
		log.Fatal(err)
	}

	// Read rows 1-2, columns 1-3 of both days into memory the application
	// owns; day 1 was never written, so it holds the fill value.
	type forecast struct{ Temperature []float32 }
	f := forecast{Temperature: make([]float32, 2*2*3)}
	if err := zarr.ReadInto(ctx, arr, []uint64{0, 1, 1}, []uint64{2, 2, 3}, f.Temperature); err != nil {
		log.Fatal(err)
	}
	fmt.Println(f.Temperature)

	// The element type must match the array's: float64 here is an error.
	_, err := zarr.ReadSlice[float64](ctx, arr, []uint64{0, 0, 0}, []uint64{1, 1, 1})
	fmt.Println(err)
	// Output:
	// [21 22 23 31 32 33 NaN NaN NaN NaN NaN NaN]
	// zarr: float64 elements for an array of float32
}

func ExampleFromValues() {
	// Types without a Go equivalent are built from Go values.
	t0 := time.Date(2024, 3, 1, 12, 0, 0, 0, time.UTC)
	times, _ := zarr.FromValues([]uint64{2}, zarr.Datetime64("s", 1), []time.Time{t0, t0.Add(time.Hour)})
	half, _ := zarr.FromValues([]uint64{3}, zarr.MustDataType("bfloat16"), []float64{1, 0.1, -2})
	v, _ := half.Values()
	fmt.Println(times.Data[:8], v)
	// Output: [64 195 225 101 0 0 0 0] [1 0.100097656 -2]
}

func ExampleOpenGroup() {
	ctx := context.Background()
	store := zarr.NewMemoryStore()
	root, _ := zarr.CreateGroup(ctx, store, "", zarr.GroupSpec{Attributes: map[string]any{"title": "demo"}}, nil)
	root.CreateArray(ctx, "obs/temp", zarr.ArraySpec{Shape: []uint64{10}, DataType: "float64"}, nil)
	zarr.ConsolidateMetadata(ctx, store, "")

	g, _ := zarr.OpenGroup(ctx, store, "", nil)
	g.Walk(ctx, func(path string, n zarr.Node) error {
		fmt.Printf("%s %T\n", path, n)
		return nil
	})
	fmt.Println(g.Consolidated())
	// Output:
	// obs *zarr.Group
	// obs/temp *zarr.Array
	// true
}

func ExampleArraySpec_Metadata() {
	doc, _ := zarr.ArraySpec{ZarrFormat: 2, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: ">i2",
		Compressors: []zarr.CodecSpec{zarr.CodecJSON("zlib", `{"level": 3}`)}}.Metadata()
	fmt.Println(string(doc))
	// Output:
	// {
	//   "shape": [
	//     4
	//   ],
	//   "chunks": [
	//     2
	//   ],
	//   "dtype": ">i2",
	//   "fill_value": 0,
	//   "order": "C",
	//   "filters": null,
	//   "dimension_separator": ".",
	//   "compressor": {
	//     "id": "zlib",
	//     "level": 3
	//   },
	//   "zarr_format": 2
	// }
}

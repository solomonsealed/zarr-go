package zarr

import (
	"fmt"
	"strings"
	"testing"
)

// numcodecs' delta adds the differences up in the type NumPy promotes dtype
// and astype to (#123), not in astype. The chunks are those zarr-python 3.4.1
// with numcodecs 0.17.1 writes, and it returns the values from them, unless
// read or the comment says otherwise.
func TestDeltaSum(t *testing.T) {
	const (
		v2 = `{"shape":[4],"chunks":[4],"dtype":%q,"fill_value":null,"order":"C","filters":[{"id":"delta","dtype":%q,"astype":%q}],"dimension_separator":".","compressor":null,"zarr_format":2}`
		v3 = `{"shape":[4],"data_type":%q,"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,` +
			`"codecs":[{"name":"numcodecs.delta","configuration":{"dtype":%q,"astype":%q}},{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{},"zarr_format":3,"node_type":"array","storage_transformers":[]}`
	)
	seconds := []float64{1.7e9, 1.7e9 + 0.5, 1.7e9 + 1, 1.7e9 + 1.5}
	for _, c := range []struct {
		dataType, dtype, astype string
		values                  any
		chunk                   string // in hex
		read                    any
	}{
		{"<f8", "<f8", "<f4", seconds, "e2a7ca4e0000003f0000003f0000003f", nil},
		{"float64", "<f8", "<f4", seconds, "e2a7ca4e0000003f0000003f0000003f", nil},
		// Rounded differences leave the same errors as in numcodecs.
		{"<f8", "<f8", "<f4", []float64{0.1, 1000.3, 0.7, -2.6}, "cdcccc3dcd0c7a4466e679c4333353c0", []float64{0.10000000149011612, 1000.3000122085214, 0.7000366225838661, -2.599963329732418}},
		// Two floats of one type add up in that type.
		{"<f4", "<f4", "<f4", []float32{0.1, 1000.3, 0.7, -2.6}, "cdcccc3dcd0c7a4466e679c4333353c0", []float32{0.1, 1000.3, 0.70001220703125, -2.599987745285034}},
		{"<f2", "<f2", "<f2", []float32{0.1, 1000.3, 0.7, -2.6}, "662ed163d0e39ac2", []float32{0.0999755859375, 1000.5, 0.5, -2.80078125}},
		{"<i4", "<i4", "<f4", []int32{1 << 24, 1<<24 + 1, 1<<24 + 2, 1<<24 + 3}, "0000804b0000803f0000803f0000803f", nil},
		{"<i2", "<i2", "<f2", []int16{2048, 2049, 2050, 2051}, "0068003c003c003c", nil},
		{"<i4", ">i4", ">f4", []int32{1, 1<<24 + 1, 2<<24 + 1, 3<<24 + 1}, "4b8000003f8000003f8000003f800000", nil},
		// Integers of float data can add up to more than an int64 or a uint64
		// holds, and are rounded at every step.
		{"<f8", "<f8", "<i8", []float64{5e18, 1e19, 1.5e19, 2e19}, "0000f444829163450000f444829163450000f444829163450000f44482916345", nil},
		{"<f8", "<f8", "<u8", []float64{1.2e19, 1.5e19, 2e19, 2.4e19}, "0000b0d86b9088a600002cf61a24a2290000f444829163450000909dceda8237", nil},
		{"<f8", "<f8", "<i8", []float64{1, 1<<53 + 4, 1<<53 + 6, 1<<53 + 8}, "0100000000000000040000000000200002000000000000000200000000000000", nil},
		// A difference below zero wraps around in a uint64, and the sum of
		// floats does not wrap back.
		{"<f8", "<f8", "<u8", []float64{5, 3, 4, 2}, "0500000000000000feffffffffffffff0100000000000000feffffffffffffff", []float64{5, 1 << 64, 1 << 64, 2 << 64}},
		// zarr-python reads 1<<62 four times, as it adds these in float64.
		{"<u8", "<u8", "<i8", []uint64{1<<62 + 1, 1<<62 + 3, 1<<62 + 4, 1<<62 + 2}, "010000000000004002000000000000000100000000000000feffffffffffffff", nil},
	} {
		t.Run(fmt.Sprint(c.dataType, " ", c.astype, " ", c.values), func(t *testing.T) {
			doc, meta, key := v2, "a/.zarray", "a/0"
			if !strings.ContainsAny(c.dataType, "<>") {
				doc, meta, key = v3, "a/zarr.json", "a/c/0"
			}
			checkFilterChunk(t, t.Context(), meta, fmt.Sprintf(doc, c.dataType, c.dtype, c.astype), key, c.values, c.chunk, c.read)
		})
	}
}

// What NumPy 2.5.4 promotes a float and another type to.
func TestSumType(t *testing.T) {
	for name, want := range map[string][3]string{ // with float16, float32 and float64
		"bool":    {"float16", "float32", "float64"},
		"int8":    {"float16", "float32", "float64"},
		"uint8":   {"float16", "float32", "float64"},
		"int16":   {"float32", "float32", "float64"},
		"uint16":  {"float32", "float32", "float64"},
		"int32":   {"float64", "float64", "float64"},
		"uint32":  {"float64", "float64", "float64"},
		"int64":   {"float64", "float64", "float64"},
		"uint64":  {"float64", "float64", "float64"},
		"float16": {"float16", "float32", "float64"},
		"float32": {"float32", "float32", "float64"},
		"float64": {"float64", "float64", "float64"},
	} {
		for i, float := range []string{"float16", "float32", "float64"} {
			a, b := MustDataType(name), MustDataType(float)
			if x, y := sumType(a, b), sumType(b, a); x.Name != want[i] || y.Name != want[i] {
				t.Errorf("%s and %s: %s and %s, want %s", name, float, x, y, want[i])
			}
		}
	}
}

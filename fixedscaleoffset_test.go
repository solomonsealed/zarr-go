package zarr

import (
	"fmt"
	"testing"
)

// NumPy converts the offset and the scale to the type of a float array before
// it computes with them: 273.15 is 273.149994 for float32 data, and for stored
// float32 numbers. A bool array and an integer make an int64 array. zarr-python
// 3.4.1 with numcodecs 0.17.1 wrote these chunks and read these values (#151).
func TestFixedScaleOffsetTypes(t *testing.T) {
	const v2, v3 = `{"id":"fixedscaleoffset","offset":%v,"scale":%v,"dtype":%q,"astype":%q}`, `{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":%v,"scale":%v,"dtype":%q,"astype":%q}},{"name":"bytes","configuration":{"endian":"little"}}`
	temperatures := []float32{272.905, 287.495, 305.685, 254.33}
	for _, c := range []struct {
		dataType, filter string
		offset, scale    any
		dtype, astype    string
		values           any
		chunk            string // in hex
		read             any    // nil: as values
	}{
		{"<f4", v2, 273.15, 100, "<f4", "<f4", temperatures, "0000c0c10060b34400604b450040ebc4", []float32{272.91, 287.5, 305.69, 254.32999}},
		{"<f4", v2, 273.15, 100, "<f4", "<i2", temperatures, "e8ff9b05b60ca6f8", []float32{272.91, 287.5, 305.69, 254.33}},
		{"float32", v3, 273.15, 100, "<f4", "<i2", temperatures, "e8ff9b05b60ca6f8", []float32{272.91, 287.5, 305.69, 254.33}},
		{"<f2", v2, 230.57, -56.24, "<f2", "<f2", []float32{149.375, 301.25, 274, 230.5}, "776cc2ebc4e80047", nil},
		{"|b1", v2, 23, 26, "|b1", "<i2", []bool{true, false, true, true}, "c4fdaafdc4fdc4fd", nil},
		{"|b1", v2, 3, "2.0", "|b1", "<f4", []bool{true, false, true, true}, "000080c00000c0c0000080c0000080c0", nil},
	} {
		t.Run(fmt.Sprint(c.dataType, " to ", c.astype), func(t *testing.T) {
			fill := "0"
			if c.dataType == "|b1" {
				fill = "false"
			}
			meta, doc := deltaDoc(4, 4, c.dataType, fill, fmt.Sprintf(c.filter, c.offset, c.scale, c.dtype, c.astype))
			key := "a/0"
			if c.filter == v3 {
				key = "a/c/0"
			}
			checkFilterChunk(t, t.Context(), meta, doc, key, c.values, c.chunk, c.read)
		})
	}
}

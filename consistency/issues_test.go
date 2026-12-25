package consistency

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"testing"

	zarr "github.com/solomonsealed/zarr-go"
)

// TestKnownPythonIssues reproduces the zarr-python 3.4 / numcodecs 0.17
// (and zarr-template) issues the consistency tests ran into and work
// around, and checks that
// Go handles each case correctly. If an issue no longer occurs upstream,
// the test fails so the workaround can be removed and the case covered.
func TestKnownPythonIssues(t *testing.T) {
	o := pythonOracle(t)
	ctx := context.Background()
	issues := []struct {
		name, what string
		goCheck    func(t *testing.T)
	}{
		{"vlen_bytes_single_write", "writing one element of a variable_length_bytes array raises TypeError", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{3}, DataType: "variable_length_bytes"})
			v, _ := zarr.FromValues([]uint64{}, a.DataType(), [][]byte{[]byte("x")})
			must(t, a.Set(ctx, v, zarr.Index(0)))
			got, _ := a.Get(ctx, zarr.Index(0))
			if got.Strings[0] != "x" {
				t.Fatalf("got %q", got.Strings[0])
			}
		}},
		{"vlen_bytes_nested", "reading one element of a sharded variable_length_bytes array returns it inside nested 0-d object arrays", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{2}, ChunkShape: []uint64{1}, ShardShape: []uint64{2}, DataType: "variable_length_bytes"})
			v, _ := zarr.FromValues([]uint64{2}, a.DataType(), []string{"a\x00", "b"})
			must(t, a.Set(ctx, v))
			got, _ := a.Get(ctx, zarr.Index(0))
			if len(got.Shape) != 0 || got.Strings[0] != "a\x00" {
				t.Fatalf("got %v %q", got.Shape, got.Strings)
			}
		}},
		{"generic_time_big_endian", "chunks of a big-endian generic timedelta64 array (\">m8[2generic]\") that hold only NaT are stored instead of deleted", func(t *testing.T) {
			s := zarr.NewMemoryStore()
			a, err := zarr.CreateArray(ctx, s, "a", zarr.ArraySpec{ZarrFormat: 2, Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: ">m8[2generic]",
				FillValue: json.RawMessage("null"), Compressors: []zarr.CodecSpec{}}, nil)
			must(t, err)
			v, _ := zarr.FromValues([]uint64{4}, a.DataType(), []int64{1, 2, math.MinInt64, math.MinInt64})
			must(t, a.Set(ctx, v))
			if _, ok, _ := s.Get(ctx, "a/1", zarr.ByteRange{}); ok {
				t.Fatal("go stored a chunk holding only NaT")
			}
		}},
		{"template_dimensions", "zarr-template (0.1.0, 0.2.0) accepts a chunk key template that does not name every coordinate (\"{0}\" on a 2-d array), giving several chunks one key", func(t *testing.T) {
			_, err := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "a", zarr.ArraySpec{Shape: []uint64{2, 4}, ChunkShape: []uint64{1, 2}, DataType: "int8",
				ChunkKeyEncoding: zarr.ChunkKeyEncoding{Name: "template", Template: "{0}"}}, nil)
			if err == nil {
				t.Fatal("go accepted the template")
			}
		}},
		{"template_ambiguous", "zarr-template (0.2.0) accepts a chunk key template with no non-digit between coordinates (\"{0}{1}\"), giving chunks (1, 11) and (11, 1) one key", func(t *testing.T) {
			spec := zarr.ArraySpec{Shape: []uint64{12, 12}, ChunkShape: []uint64{1, 1}, DataType: "uint8", Compressors: []zarr.CodecSpec{},
				ChunkKeyEncoding: zarr.ChunkKeyEncoding{Name: "template", Template: "{0}{1}"}}
			if _, err := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "a", spec, nil); err == nil {
				t.Fatal("go accepted the template")
			}
			// Go reads such arrays, as zarr-python wrote them, but does
			// not write them.
			spec.ChunkKeyEncoding.Template = "{0}_{1}"
			s := zarr.NewMemoryStore()
			_, err := zarr.CreateArray(ctx, s, "a", spec, nil)
			must(t, err)
			doc, _, _ := s.Get(ctx, "a/zarr.json", zarr.ByteRange{})
			must(t, s.Set(ctx, "a/zarr.json", bytes.Replace(doc, []byte(`{0}_{1}`), []byte(`{0}{1}`), 1)))
			must(t, s.Set(ctx, "a/111", []byte{9}))
			a, err := zarr.OpenArray(ctx, s, "a", nil)
			must(t, err)
			got, err := a.GetCoordinates(ctx, []int64{1, 11}, []int64{11, 1})
			if err != nil || !bytes.Equal(got.Data, []byte{9, 9}) {
				t.Fatalf("go read %v, %v", got, err)
			}
			v, _ := zarr.FromSlice([]uint64{}, []uint8{7})
			if err := a.Set(ctx, v, zarr.Index(1), zarr.Index(11)); !errors.Is(err, zarr.ErrReadOnly) {
				t.Fatalf("go wrote the array: %v", err)
			}
		}},
		{"quantize_astype", "numcodecs.quantize with an astype other than its dtype cannot be read back (the v3 wrapper does not propagate the type)", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{4}, DataType: "float32", Compressors: []zarr.CodecSpec{},
				Filters: []zarr.CodecSpec{zarr.CodecJSON("numcodecs.quantize", `{"digits": 1, "dtype": "<f4", "astype": "<f2"}`)}})
			v, _ := zarr.FromSlice([]uint64{4}, []float32{0, 1.25, 2, 3})
			must(t, a.Set(ctx, v))
			got, _ := a.ReadAll(ctx)
			vals, _ := got.Values()
			if vals.([]float32)[1] != 1.25 {
				t.Fatalf("got %v", vals)
			}
		}},
		{"bitround_f_order", "numcodecs.BitRound on Zarr v2 F-order arrays scrambles the data (its copy() is C-ordered)", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{ZarrFormat: 2, Shape: []uint64{4, 3}, DataType: "<f4", Order: "F", Compressors: []zarr.CodecSpec{},
				Filters: []zarr.CodecSpec{zarr.CodecJSON("bitround", `{"keepbits": 10}`)}})
			x := make([]float32, 12)
			for i := range x {
				x[i] = float32(i)
			}
			v, _ := zarr.FromSlice([]uint64{4, 3}, x)
			must(t, a.Set(ctx, v))
			got, _ := a.ReadAll(ctx)
			if !bytes.Equal(got.Data, v.Data) {
				t.Fatalf("round trip changed the data")
			}
		}},
		{"ellipsis_with_array", "an Ellipsis after an integer array in an orthogonal selection raises ValueError (replace_ellipsis compares with ==)", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{3, 3}, DataType: "int8"})
			got, err := a.Get(ctx, zarr.Indices(0, 2), zarr.Ellipsis)
			if err != nil || len(got.Shape) != 2 || got.Shape[0] != 2 {
				t.Fatalf("got %v, %v", got, err)
			}
		}},
		{"overwrite_inside_array", "creating a node with overwrite=True at a path inside an array (\"a/c\") deletes the array's chunks below it, then refuses to create the node", func(t *testing.T) {
			s := zarr.NewMemoryStore()
			a, err := zarr.CreateArray(ctx, s, "a", zarr.ArraySpec{Shape: []uint64{4}, ChunkShape: []uint64{2}, DataType: "int16", Compressors: []zarr.CodecSpec{}}, nil)
			must(t, err)
			v, _ := zarr.FromSlice([]uint64{4}, []int16{1, 2, 3, 4})
			must(t, a.Set(ctx, v))
			if _, err := zarr.CreateGroup(ctx, s, "a/c", zarr.GroupSpec{}, &zarr.CreateOptions{Overwrite: true}); err == nil {
				t.Fatal("go created a group inside an array")
			}
			got, _ := a.ReadAll(ctx)
			if !bytes.Equal(got.Data, v.Data) {
				t.Fatalf("go changed the array: %v", got.Data)
			}
		}},
		{"nan_fill_bits", "a Zarr v3 NaN fill_value other than \"NaN\" is written back as \"NaN\", and read without its payload (float16) or quieted (signaling NaNs): zarr-python holds it as a Python float", func(t *testing.T) {
			for _, c := range []struct{ dt, fill, want string }{{"float32", "0x7fc00001", "0100c07f"}, {"float16", "0x7e01", "017e"}, {"float32", "0x7f800001", "0100807f"}} {
				a, _ := storedV3(t, c.dt, c.fill)
				got, _ := a.Get(ctx, zarr.Index(0))
				doc, _ := a.Metadata().Document()
				if hex.EncodeToString(got.Data) != c.want || !bytes.Contains(doc, []byte(`"fill_value": "`+c.fill+`"`)) {
					t.Fatalf("%s %s: go reads % x and writes back\n%s", c.dt, c.fill, got.Data, doc)
				}
			}
		}},
		{"hex_fill_width", "a Zarr v3 hex fill_value is read by its number of digits (4, 8 or 16: float16, float32 or float64), not by the data type: \"0x3c00\" is 1.0 in a float32 array (TensorStore reads it zero-extended)", func(t *testing.T) {
			st := zarr.NewMemoryStore()
			must(t, st.Set(ctx, "a/zarr.json", []byte(storedV3Doc("float32", "0x3c00"))))
			if _, err := zarr.OpenArray(ctx, st, "a", nil); err == nil {
				t.Fatal("go accepted 4 hex digits for float32")
			}
		}},
		{"nan_fill_chunks", "any NaN counts as a NaN fill_value: a chunk of NaNs with other bits is not stored, and reads back as the fill (Go does the same, so both store the same chunks)", func(t *testing.T) {
			a, st := storedV3(t, "float64", "0x7ff00000000007a2")
			v, _ := zarr.FromSlice([]uint64{2}, []float64{math.NaN(), math.NaN()})
			must(t, a.Set(ctx, v))
			got, _ := a.Get(ctx, zarr.Index(0))
			if _, stored, _ := st.Get(ctx, "a/c/0", zarr.ByteRange{}); stored || hex.EncodeToString(got.Data) != "a20700000000f07f" {
				t.Fatalf("go stored the chunk (%v) and reads % x", stored, got.Data)
			}
		}},
		{"sharding_transposed_chunk", "a sharding codec after a transpose has its inner chunk shape checked against the chunk before the transpose: (3, 2) is refused for a (4, 6) chunk, though it splits the transposed (6, 4) chunk, and (2, 3) is taken and loses the last row", func(t *testing.T) {
			spec := func(inner ...uint64) zarr.ArraySpec {
				return zarr.ArraySpec{Shape: []uint64{4, 6}, ChunkShape: []uint64{4, 6}, DataType: "int16", Compressors: []zarr.CodecSpec{},
					Filters: []zarr.CodecSpec{zarr.Transpose([]int{1, 0})}, Serializer: &[]zarr.CodecSpec{zarr.Sharding(inner, []zarr.CodecSpec{zarr.BytesLE()}, nil, "end")}[0]}
			}
			// Go refuses both: (2, 3) does not split the transposed chunk,
			// and zarr-python cannot open (3, 2).
			for _, inner := range [][]uint64{{2, 3}, {3, 2}} {
				if _, err := zarr.CreateArray(ctx, zarr.NewMemoryStore(), "a", spec(inner...), nil); err == nil {
					t.Fatalf("go created inner chunks %v", inner)
				}
			}
		}},
		{"filtered_shard_lost", "a chunk is not stored if a filter before the sharding codec encodes it to the fill value everywhere, though its data is not the fill value: 5, 10, 15, 20 through delta with fill value 5 read back as 5, 5, 5, 5", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{4}, DataType: "int32", FillValue: 5, Compressors: []zarr.CodecSpec{},
				Filters:    []zarr.CodecSpec{zarr.CodecJSON("numcodecs.delta", `{"dtype": "<i4"}`)},
				Serializer: &[]zarr.CodecSpec{zarr.Sharding([]uint64{2}, []zarr.CodecSpec{zarr.BytesLE()}, nil, "end")}[0]})
			v, _ := zarr.FromSlice([]uint64{4}, []int32{5, 10, 15, 20})
			must(t, a.Set(ctx, v))
			got, _ := a.ReadAll(ctx)
			if !bytes.Equal(got.Data, v.Data) {
				t.Fatalf("round trip changed the data: % x", got.Data)
			}
		}},
		{"empty_buffers", "numcodecs LZ4, Zstd and Blosc cannot decode their own output for empty buffers, and Fletcher32 cannot encode one", func(t *testing.T) {
			for _, spec := range []string{`{"name": "numcodecs.lz4"}`, `{"name": "numcodecs.zstd"}`, `{"name": "numcodecs.blosc"}`, `{"name": "numcodecs.fletcher32"}`} {
				var cs zarr.CodecSpec
				must(t, cs.UnmarshalJSON([]byte(spec)))
				c, err := zarr.NewCodec(cs, zarr.ChunkSpec{DataType: zarr.MustDataType("uint8")})
				must(t, err)
				bc := c.(zarr.BytesToBytesCodec)
				enc, err := bc.Encode(nil)
				must(t, err)
				if dec, err := bc.Decode(enc); err != nil || len(dec) != 0 {
					t.Fatalf("%s: %v", spec, err)
				}
			}
		}},
		{"append_axis", "Array.append with a negative axis, an axis past the last, or on a 0-d array writes the data over the array instead of appending it", func(t *testing.T) {
			a := newArray(t, zarr.ArraySpec{Shape: []uint64{2, 3}, ChunkShape: []uint64{2, 2}, DataType: "int16"})
			v, _ := zarr.FromSlice([]uint64{2, 3}, []int16{9, 9, 9, 9, 9, 9})
			must(t, a.Append(ctx, v, -1))
			if !slices.Equal(a.Shape(), []uint64{2, 6}) {
				t.Fatalf("go appended along axis -1 to shape %v", a.Shape())
			}
			if err := a.Append(ctx, v, 2); err == nil {
				t.Fatal("go appended along axis 2 of a 2-d array")
			}
			s := newArray(t, zarr.ArraySpec{Shape: []uint64{}, DataType: "int16"})
			one, _ := zarr.FromSlice([]uint64{}, []int16{5})
			if err := s.Append(ctx, one, 0); err == nil {
				t.Fatal("go appended to a 0-d array")
			}
		}},
	}
	for _, is := range issues {
		t.Run(is.name, func(t *testing.T) {
			var res struct {
				Occurs bool   `json:"occurs"`
				Detail string `json:"detail"`
			}
			if err := o.call("known_issue", map[string]any{"name": is.name, "store": t.TempDir()}, &res); err != nil {
				t.Fatal(err)
			}
			if !res.Occurs {
				t.Errorf("fixed upstream? %s no longer occurs; remove its workaround in the tests", is.what)
			} else {
				t.Logf("zarr-python: %s (%s)", is.what, res.Detail)
			}
			if is.goCheck != nil {
				is.goCheck(t)
			}
		})
	}
}

// storedV3Doc is a little-endian 1-d Zarr v3 array of two elements, as
// oracle.py's _stored_v3 stores it.
func storedV3Doc(dataType, fill string) string {
	return v3Doc(`[2]`, `"`+dataType+`"`, regular(`[2]`), `"`+fill+`"`, bytesLE, ``)
}

func storedV3(t *testing.T, dataType, fill string) (*zarr.Array, *zarr.MemoryStore) {
	t.Helper()
	ctx := context.Background()
	st := zarr.NewMemoryStore()
	must(t, st.Set(ctx, "a/zarr.json", []byte(storedV3Doc(dataType, fill))))
	a, err := zarr.OpenArray(ctx, st, "a", nil)
	must(t, err)
	return a, st
}

func newArray(t *testing.T, spec zarr.ArraySpec) *zarr.Array {
	t.Helper()
	a, err := zarr.CreateArray(context.Background(), zarr.NewMemoryStore(), "a", spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

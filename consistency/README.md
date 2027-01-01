# Consistency with zarr-python

The tests in this directory check that this package and
[zarr-python](https://github.com/zarr-developers/zarr-python) (3.4.2, with
numcodecs 0.17.1; see `requirements.txt`) agree, in both directions, on
everything they both support. They drive zarr-python through
`oracle.py`, a small JSON-lines server, apply the same operations with both
implementations, and require that:

- **metadata is byte-identical**: `zarr.json`, `.zarray`, `.zattrs`, `.zgroup`
  and consolidated metadata, as zarr-python formats them;
- **stores hold the same keys** after every operation, so the same chunks
  exist and the same ones were deleted;
- **chunks are byte-identical** wherever the codecs are deterministic,
  including blosc (blosclz, lz4, lz4hc), LZ4 and bz2. With zstd, gzip, zlib
  and lzma, whose Go implementations compress differently, each
  implementation must decode the other's chunks to the same values;
- **reads agree**: Go and zarr-python read the same values from both stores,
  for whole arrays and for random selections of every kind (basic,
  orthogonal, coordinate, mask and block), and both refuse the same invalid
  ones.

## Running

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r consistency/requirements.txt
ZARR_PYTHON=.venv/bin/python go test ./consistency/
```

A run takes about a minute and ends with a summary line, e.g.

```
consistency: 506 array cases, 7704 operations, 63767 comparisons (31030 chunks byte-identical, 11540 chunks decoded and compared), 544 operations both refused
```

`TestRandomCases` takes `-zarr.cases=N` and `-zarr.seed=S` for longer runs.

Without `ZARR_PYTHON`, the live tests skip and `TestFixtures`,
`TestHierarchyFixtures`, `TestAppendFixtures` and
`TestConsolidatedHandleFixtures` check Go against recordings of
zarr-python's stores and answers in `testdata/fixtures` (403 arrays, four
hierarchies, seven append cases and two hierarchies changed through
consolidated metadata, about 2 MB). Re-record them after changing a case:

```sh
ZARR_PYTHON=.venv/bin/python go test ./consistency/ -run TestFixtures -zarr.record
```

That records them all. To record only the appends and the changes through
consolidated metadata, run `-run 'TestAppendFixtures|TestConsolidatedHandleFixtures'`
instead.

## What is covered

| Test | What it compares |
|---|---|
| `TestDataTypesV3`, `TestDataTypesV2` | Every data type, with interesting fill values (NaN, -0.0, ±Infinity, int64 and uint64 extremes, NaT, non-ASCII strings, structs); v2 also in Fortran order, big-endian and with `null` fill values. |
| `TestCodecsV3`, `TestCodecsV2` | Every codec as zarr-python's `create_array` takes it: `bytes` (both endians, structs, UTF-32), `transpose`, `gzip`, `zstd`, `crc32c`, `blosc` (all compressors and shuffles), the `numcodecs.*` compressors, checksums and filters, `scale_offset` and `cast_value`; in v2, numcodecs filters and compressors including `categorize`. |
| `TestSharding` | Morton order of inner chunks (including grids that fill under a quarter of their Morton codes, which Go orders by sorting), edge shards, `index_location`, custom index codecs, nested sharding, codecs outside sharding, `write_empty_chunks`, and partial shard writes. |
| `TestGridsAndKeys`, `TestShapes` | Rectilinear grids, chunk key encodings (including the zarr-extensions `template` encoding, through the zarr-template package), 0-d arrays (resized too), empty dimensions, chunks larger than the array, dimension names, attributes. |
| `TestRandomCases` | Random combinations of all of the above. |
| `TestStoredDocuments` | Metadata other programs stored, opened by both: the invalid chunk shapes zarr-python 3.4.1 repairs (sizes of 0, `false` and `true`, float edges, "regular" grids listing edges; written by zarr-python 2.18–3.3), v2 data types spelled with a byte order that does not apply (netCDF-C, Zarr.jl, jzarr), `μs` and scaled generic time units, fill values of big-endian v2 structs (as base64 and as objects), extra fields, the `template` chunk key encoding as zarr-template 0.1 stored it (`"format"`), float fill values as hex bit patterns (NaNs with payloads and signs, -0.0, infinities, complex components), NaN and ±Infinity attributes, NaN and ±Infinity written bare in fill values (floats, complex components, struct fields; v3 and v2) and codec configurations (`scale_offset`, `numcodecs.fixedscaleoffset`), and documents both must refuse (invalid chunk sizes, compressed shard indexes, indivisible nested shards, hex fills for integers, of the wrong width or in v2). Both must write back the same documents and agree after writes, resizes and attribute updates. |
| `TestTruncatedShards`, `TestStoredGroups`, `TestConsolidatedRepairs` | Shards too short for their index are refused on every path; group extra fields are kept, written back and consolidated, or refused, and NaN and ±Infinity attributes (bare in JSON, as Python writes them) are kept; consolidated metadata keeps a document as stored until its repair is stored. |
| `TestNonFiniteAttributes` | Bare NaN and ±Infinity in array attributes (nested, and beside strings spelled like the markers Go once decoded them to), consolidated and then resized through the consolidated metadata and directly, in v3 and v2. |
| `TestDatetimeConversions` | Times converted to datetime64 counts and back, against NumPy's casts between units: 3,000 random times and 3,000 random counts (others with `-zarr.seed`) in every unit with scale factors up to 10^9, before and after 1970, at the limits of int64 nanoseconds and far beyond. Where NumPy overflows, against the exact result. |
| `TestAttributeJSON` | Attributes stored in Zarr v3 and v2 arrays and written back: 300 documents (more with `-zarr.seed`) mixing number spellings (`-0`, exponents, overflow to infinity, integers beyond 64 bits), string escapes and non-ASCII text, duplicate keys, NaN and ±Infinity, byte-identical with zarr-python's `json.dumps`. |
| `TestHierarchy` | Groups, implicit parents, attributes and consolidated metadata (v2 and v3), and member listings, with text files beside the nodes. |
| `TestAppend` | Appends along each axis of 1-d and 2-d arrays (regular, sharded, with edge chunks, all-fill data, zero elements, strings, zstd, v2 in Fortran order), compared after each one. Two appends both must refuse (data of another rank, and of another length along the other axis) leave both stores byte-identical, and the Go array, opened again, keeps its shape and appends from there. |
| `TestConsolidatedHandles` | Writes, appends, resizes and attribute updates of arrays and groups (the root included) through handles opened from consolidated metadata, in v3 and v2: every stored file compared after each change, then every array read by both from both stores, on its own and through the consolidated metadata, which still holds the arrays as they were consolidated. |
| `TestReconsolidation` | Consolidating a group again after a group below it was consolidated and then changed, and a consolidated group that lists no members, followed by a new member. |
| `TestMixedFormats` | Hierarchies mixing Zarr v2 and v3 (built by Go, since zarr-python adds documents of both formats to the root): a group lists and consolidates only nodes of its format, and of a path holding both, the one of its format. |
| `TestOverwrite` | Creating groups and arrays with overwrite over groups with members, arrays with chunks, files without Zarr metadata and the root: the same files remain. |
| `TestZipStores` | Zip archives written by zarr-python's `ZipStore` and by Go's `CreateZipStore`: the same entries, listed and read the same by both. |
| `TestCodecParity` | 201 codec configurations on buffers from 0 bytes to 300 KB: byte-identical output where deterministic, and each side decoding the other's output. |
| `TestCastValue` | The `cast_value` codec against cast-value-rs, which zarr-python's codec runs: every pair of the integer and float types both support, every rounding mode and `out_of_range` rule, value by value on range limits, halfway points, integers beyond 2^53 and special values, including the values both refuse. |
| `TestDeltaFirstNumber` | The first number of a chunk through `delta`, for every pair of the number types both support: Go refuses the ones numcodecs refuses because they do not fit a signed integer `astype`, and no others. The exception is unsigned numbers that wrap around and back: Go writes them, and numcodecs reads them from Go's chunk (not checked for uint64, which it adds up in float64). |
| `TestNarrowFloats` | bfloat16, float8, float6 and float4 conversions against ml_dtypes: every bit pattern decoded, and values around every representable number and halfway point encoded. |
| `TestTensorStore` | The zarr-extensions data types zarr-python lacks (bfloat16, float8, float4, int2, int4), against TensorStore's zarr3 driver. |
| `TestKnownPythonIssues` | The zarr-python and numcodecs issues below: it reproduces each one, checks Go's behaviour, and fails if an issue is fixed upstream so its workaround can be removed. |

## Issues found in zarr-python 3.4 / numcodecs 0.17

The comparison works around these; Go handles each case correctly.

- Writing a single element of a `variable_length_bytes` array raises
  `TypeError: Expected bytes, got numpy.ndarray`.
- Reading a single element of a sharded `variable_length_bytes` array
  returns it inside nested 0-d object arrays.
- Chunks of a big-endian generic `timedelta64` array (`">m8[2generic]"`)
  that hold only NaT are stored instead of deleted.
- `numcodecs.quantize` with an `astype` other than its `dtype` cannot be read
  back: the v3 wrapper does not pass the new type to the next codec.
- `numcodecs.bitround` on Zarr v2 arrays with `order="F"` scrambles the data,
  because `BitRound` copies the array in C order.
- An `Ellipsis` after an integer array in an orthogonal selection raises
  `ValueError` (`replace_ellipsis` compares items with `==`).
- `Array.append` with a negative axis, an axis past the last, or on a 0-d
  array writes the data over the array instead of appending it: the
  shape check skips only the dimension whose index equals the axis, so
  data of the array's whole shape passes and is written over it. Go counts a negative axis from the end, as NumPy does, and refuses the
  others. `TestAppend` appends along axes from 0.
- numcodecs' LZ4, Zstd and Blosc cannot decode their own output for an empty
  buffer, and Fletcher32 cannot encode one.
- Creating a group or array with `overwrite=True` at a path inside an array
  (such as `a/c`) deletes the array's chunks below that path, then raises
  `ValueError` because the parent is an array. Go refuses before deleting
  anything.
- `cast_value` (cast-value-rs 0.5.1) on x86_64 rounds float64 to float16
  twice, through float32, with `nearest-even` and `nearest-away`: the
  `half` crate's F16C path converts `f as f32` first. A float64 just past a
  float16 halfway point, such as 1 + 2^-11 + 2^-40, then rounds the wrong
  way. Go rounds once, as the specification requires and as cast-value-rs
  does on arm64; `TestCastValue` logs these casts instead of failing.
- Writes with repeated integer indices have no defined winner: zarr-python
  orders them with an unstable `argsort`. The tests write unique indices.
- zarr-template (0.1.0 and 0.2.0) accepts a template that does not name every chunk
  coordinate (`"{0}"` on a 2-d array), so several chunks share a key; the
  specification requires an error, which Go gives.
- zarr-template (0.2.0) also accepts a template with no non-digit between
  two coordinates: `"{0}{1}"` gives chunks (1, 11) and (11, 1) the key
  `111`, so writing one overwrites the other. Go refuses to create such
  arrays, and opens those stored with one read-only. The random templates
  always separate coordinates.
- A Zarr v3 NaN fill value other than `"NaN"` is held as a Python float:
  it is written back as `"NaN"`, losing its payload and sign; float16 NaNs
  lose their payload when read, and signaling NaNs are quieted. Go keeps
  the bits and writes the hex pattern back. Arrays with such fill values
  are compared after putting it back in zarr-python's documents.
- A sharding codec after a `transpose` has its inner chunk shape checked
  against the array's chunk shape, not against the transposed chunk it
  splits. For 4 × 6 chunks transposed to 6 × 4, inner chunks of 3 × 2 are
  refused, and arrays stored with them cannot be opened; 2 × 3 is taken,
  covers only 6 × 3, and the last row reads as the first. Go requires both:
  it refuses to create either, and reads stored arrays whose inner chunks
  split the transposed chunk.
- A chunk is not stored if a filter before the sharding codec encodes it to
  the fill value everywhere, though its data is not the fill value: 5, 10,
  15, 20 through `numcodecs.delta` with fill value 5 read back as 5, 5, 5, 5.
  Go stores a shard whose index marks every inner chunk missing, which both
  read as the data.
- A Zarr v3 hex fill value is read by its number of digits (4, 8 or 16 as
  float16, float32 or float64), not by the data type: `"0x3c00"` is 1.0 in
  a float32 array, where TensorStore reads it zero-extended. Go refuses hex
  of the wrong width.

Two rules are shared rather than worked around. Any NaN counts as a NaN fill
value, so a chunk of NaNs with other bits is not stored and reads back as
the fill; Go does the same so that both store the same chunks. And in shards
behind a `numcodecs.*` filter, a missing inner chunk holds the array's fill
value converted to the filter's output type, not the filtered fill value,
which the specifications of `scale_offset` and `cast_value` prescribe for
those. The inner chunks left out there can differ, but each reads the
other's shards. Behind `bitround` (unless it keeps every bit), zarr-python
also stores those that hold a fill value other than 0, because it compares
their bit patterns with it. And where a filter turns `timedelta64` into
integers, Go stores those that hold the fill value: for most units,
zarr-python cannot read a shard without them.

zarr-python 3.4.1 fixed one issue listed for 3.4.0: reading a single
element of a `variable_length_bytes` array no longer drops trailing NUL
bytes. zarr-python 3.4.2 fixed another: `zarr.open_array(..., config=...)`
ignored `write_empty_chunks`. cast-value-rs 0.5 fixed a third: it treated a
float of exactly 2^63 (2^64) as within int64 (uint64) range.

Two differences are by design: TensorStore orders inner chunks within a shard
differently from zarr-python (the spec leaves the order open), so sharded
arrays are compared with it by value; and multi-threaded blosc in numcodecs
is not deterministic, which zarr-python avoids by disabling blosc threads.

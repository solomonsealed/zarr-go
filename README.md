# zarr-go

A pure-Go implementation of [Zarr](https://zarr.dev), formats 2 and 3: arrays
and groups, every data type zarr-python 3 supports, its codecs and the
numcodecs ones apart from those under [Limitations](#limitations), the
zarr-extensions data types and codecs listed below, sharding with partial
reads and writes, and NumPy-style selections. It has no cgo, and builds for
`GOOS=js GOARCH=wasm` and `wasip1`.

It is checked against zarr-python (3.4.2), both ways: the same operations
through both implementations produce byte-identical metadata, the same
stored keys, byte-identical chunks wherever the codecs are deterministic,
and the same values on read. See [consistency](consistency/README.md).

```sh
go get github.com/solomonsealed/zarr-go
```

```go
import zarr "github.com/solomonsealed/zarr-go"
```

## Quick start

```go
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
```

## Features

**Formats.** Zarr v3 (`zarr.json`) and v2 (`.zarray`, `.zattrs`, `.zgroup`),
including v2 `order: "F"`, `dimension_separator`, big-endian dtypes, `null`
fill values and object arrays with `vlen-utf8`/`vlen-bytes`. Metadata is
written exactly as zarr-python writes it, key order and formatting included.

**Data types.** `bool`, `int8`–`int64`, `uint8`–`uint64`, `float16/32/64`,
`complex64/128`, `string`, `variable_length_bytes`, `fixed_length_utf32`,
`null_terminated_bytes`, `raw_bytes`, `rN`, `numpy.datetime64` and
`numpy.timedelta64` (any unit and scale factor), `struct` (and the legacy
`structured`), and the zarr-extensions types `bfloat16`, `float8_*`,
`float6_*`, `float4_e2m1fn`, `int2`, `int4`, `uint2`, `uint4` and
`complex_*`. Narrow float conversions match ml_dtypes bit for bit.

**Codecs** (all encode and decode):

| | |
|---|---|
| Array to array | `transpose`, `scale_offset`, `cast_value`, `numcodecs.delta`, `fixedscaleoffset`, `quantize`, `astype`, `packbits`, `bitround`, and `categorize` (v2) |
| Array to bytes | `bytes` (both endians), `vlen-utf8`, `vlen-bytes`, `sharding_indexed` |
| Bytes to bytes | `zstd`, `gzip`, `blosc` (blosclz, lz4, lz4hc, snappy, zlib, zstd; byte and bit shuffle), `crc32c`, and `numcodecs.zlib`, `gzip`, `bz2`, `lzma`, `lz4`, `zstd`, `blosc`, `shuffle`, `crc32`, `crc32c`, `adler32`, `fletcher32`, `jenkins_lookup3`, `base64` |

Blosc (blosclz, lz4, lz4hc), LZ4 and bz2 are ports of the C code numcodecs
uses and produce identical bytes. zstd, gzip, zlib and lzma interoperate with
the C libraries but compress differently. Add codecs of any kind with
`RegisterCodec`.

A write compresses as many chunks at once as `Options.Concurrency` and
`GOMAXPROCS` allow. For chunks of 1 MiB, each zstd encoder in use takes 3 to
7 MiB, and 37 MiB from level 10 on (from `clevel` 6 on in blosc). Encoders that
are not used are left to the garbage collector.

**Decoded chunks.** Built-in decompressors use the size implied by a
fixed-width chunk and its codecs. For a compressor behind
`sharding_indexed` that is twice the size of the index and the uncompressed
inner chunks, or 64 KiB and ten times the stored size if that is more,
because some writers leave the old bytes of a changed inner chunk in the
shard. A shard with more unused space than that is refused; a codec
registered in place of the built-in one has no limit. Chunks beyond a limit
fail with `ErrChunkTooLarge`.

To bound reads of `vlen-utf8` and `vlen-bytes`, set
`Options.MaxVlenChunkBytes` to a positive byte count. Include four bytes for
the item count and four bytes per item for lengths. The default leaves these
chunks unlimited. In sharded arrays it limits each inner chunk and, through
them, what a compressor behind the shard may decompress to. It does not
bound a selection, codec work buffers or intermediate data after a custom
codec with unknown encoded size.

**Parts of uncompressed chunks.** If a chunk is stored without a compressor,
filter or checksum, a read asks only for the bytes from the first element it
needs to the last one. The store has to report the size of the value
(`ReportValue`), or a chunk of the wrong length would pass unnoticed: the stores
of this module do, except `ZipStore`, whose checksum needs the whole chunk.

**Sharding.** Reads fetch the shard index with one ranged request, then only
the inner chunks a selection needs, coalescing nearby ones into one request
as zarr-python does. Writes decode and re-encode only the inner chunks they
touch, copy the others' bytes, and lay the shard out in zarr-python's Morton
order. One read or write decodes or encodes up to `Options.Concurrency` inner
chunks at once. Nested sharding, `index_location: "start"` and any fixed-size
index codecs work.

A program that reads many small parts of the same shards, such as a tile
server, can set `Options.ShardIndexCacheBytes`. The array then keeps the
indexes of the shards it read last, and each further part takes one request
instead of two. An index is only used together with inner chunks of the same
version of the shard, so the store has to report versions (`ReportValue`). The
stores of `httpstore` do if the server sends strong ETags. If a shard was
rewritten, by whatever program, the read finds out and reads the new index.

**Selections.** Every zarr-python selection kind, for reading and writing:

| zarr-python | Go |
|---|---|
| `a[1, 2:8:2, :]`, `a.oindex[[3, 0], mask]` | `a.Get(ctx, zarr.Index(1), zarr.SliceStep(2, 8, 2), zarr.All())`, `a.Get(ctx, zarr.Indices(3, 0), zarr.Mask(m...))` |
| `a.vindex[[0, 2], [1, 3]]` | `a.GetCoordinates(ctx, []int64{0, 2}, []int64{1, 3})` |
| `a.vindex[mask_array]` | `a.GetMask(ctx, mask)` |
| `a.blocks[1, :2]` | `a.GetBlocks(ctx, zarr.Index(1), zarr.Slice(0, 2))` |
| `a[...] = v` | `a.Set(ctx, v)`, `SetCoordinates`, `SetMask`, `SetBlocks` |

Negative indices, steps, unordered and repeated indices, `Ellipsis` and
NumPy broadcasting of written values work as in zarr-python. Steps must be
positive: a negative step is refused with `ErrUnsupported`, as zarr-python
refuses it.
`ParseSelector` parses the same syntax from strings (`"::2, [3, -1], ..."`).

**Writes** follow zarr-python: partly covered chunks are read, merged and
rewritten; chunks that end up holding only the fill value are deleted (or
kept, with `Options.WriteEmptyChunks`); `Resize` and `Append` delete chunks
outside the new shape. Where more than 2^20 chunk positions lie outside, as
when a sparse array over a huge grid shrinks, `Resize` lists the store and
deletes the chunks stored there (zarr-python visits every position), so the
store must then be listable. `Resize` refuses, before changing anything, a
shape the array could not be opened with, such as a rectilinear chunk too
large for memory. `Append` checks its data before the array grows; if
writing fails after that, the array keeps its new length.

**Chunk grids and keys.** Regular and rectilinear (variable chunk sizes)
grids. New arrays refuse what zarr-python's `create_array` refuses: chunk
and shard sizes of 0, and empty rectilinear edge lists (`nil` repeats the
chunk size). Rectilinear edges must sum to the dimension's length, except
that a dimension of length 0 takes any edges: the chunks it grows into.
The `default` and `v2` chunk key encodings, and the zarr-extensions
[`template`](https://github.com/zarr-developers/zarr-extensions/tree/main/chunk-key-encodings/template)
encoding, which builds keys from a template such as `"{-1}/{*:03}.tif"`
(`ChunkKeyEncoding{Name: "template", Template: ..., Separator: "_"}`). Its
configuration is stored as `"template"`, as zarr-template 0.2 writes it;
the `"format"` that 0.1 wrote is read and written back as `"template"`.
Every chunk needs its own key, so new arrays need a non-digit between each
coordinate and the next, including in the separator when `{*}` takes more
than one: `"{0}{1}"` gives chunks (1, 11) and (11, 1) the key `111`, and
padding (`"{0:02}{1:02}"`) is only a minimum width. zarr-python creates
such arrays; Go opens them read-only, with writes, appends and resizes
failing with `ErrReadOnly`.

**Limiting element size.** Set `Options.MaxElementBytes` when opening or
creating arrays to refuse fixed-size elements wider than that many bytes
before allocating their fill values. This counts the full width of a
structured element. For standalone documents, use `ParseMetadataWithOptions`
or `ParseMetadataV2WithOptions`. Zero (the default) adds no limit.
Variable-length values and total chunk sizes need separate bounds.

**Metadata other programs wrote.** Invalid metadata that zarr-python 3.4.1
reads leniently is read the same way: chunk sizes stored as 0 or `false` (by
zarr-python 2.18–3.3 for arrays with a zero-length axis) as 1, or the inner
chunk size when sharded; `true` as 1; float rectilinear edges as integers;
and "regular" grids listing chunk edges as rectilinear. When a repair moves
chunks, `Metadata.RepairPending` reports it, and the array stores the
repaired metadata before its first write. Zarr v2 dtypes such as `"<u1"`
(netCDF-C, Zarr.jl, jzarr) are read and written back as `"|u1"`, as
zarr-python does. Attributes may hold NaN and ±Infinity, which Python's json
writes bare (`NaN`, `Infinity`, `-Infinity`): Go reads them as float64
values and writes them back bare, also from consolidated metadata.

**Hierarchies.** `CreateGroup`, `OpenGroup`, `Group.Members`, `Walk`,
attributes, extra fields of Zarr v3 groups (objects with
`"must_understand": false`, kept and written back), and consolidated metadata
in both zarr-python formats (`ConsolidateMetadata`; opening a group uses it
automatically). Consolidating reads every node from the store, not from older
consolidated metadata of the groups below, and a group opened with
consolidated metadata lists only the members it holds, none if it holds none,
both as zarr-python does. Setting a consolidated group's attributes stores
the consolidated metadata it holds with them, as zarr-python does: in a
group opened from its parent's, the part below it, so that opened on its
own it lists the same members. As in zarr-python, a group's members are the nodes
of its Zarr format (other entries, such as a `README.txt` beside them, are
skipped); `Open` finds either. Creating a node with `Overwrite`
deletes everything under its path first, as zarr-python does, but only after
validating the new node and checking that the path is not inside an array of
either Zarr format. In a `LocalStore` it removes symbolic links below the path
and keeps what they point to. A path that is itself a link is refused before
anything is deleted, both as in zarr-python. The store's own directory may be
a link. A store with neither `List` nor its own `DeleteDir` (see
Stores) cannot show what is under the path, so creating over a node there
fails with `ErrExists` even with `Overwrite`, before anything is deleted.
Wrapping a store in a struct that embeds `WritableStore` hides its `List`;
forward `List` and `ListDir` to keep `Overwrite` working. (zarr-python
refuses `overwrite` on such stores even where no node is.) `SetAttributes`
stores a copy of the attributes it is given, and `Attributes` returns a copy:
changing either map afterwards, or the slices and maps in it, changes neither
the node nor what it stores.

**Stores.** `MemoryStore`, `LocalStore` (zarr-python's directory layout and
file modes, which follow the umask; atomic writes through temporary files
named `.zarr-go-tmp-…`, a prefix no key may use), `ZipStore`, and `FSStore`
for any `io/fs.FS` such as `embed.FS`; in the `httpstore` package,
`httpstore.NewS3` (AWS, R2, MinIO, GCS interoperability; SigV4; read, write
and list), `httpstore.New`
(plain HTTP, read-only, with Range requests) and `httpstore.NewObject` (one
object, such as a COG, read at exactly its URL, which may be pre-signed).
They are separate so that programs not using them, such as WebAssembly
builds with their own HTTP client, do not link `net/http`. A `Store` is a
small interface: `Get` with an
optional byte range (including suffix ranges), plus `Set`/`Delete` and
`List`/`ListDir` for writable and listable stores. A range that does not
lie inside a value is a `*RangeError` (`errors.Is(err, ErrOutOfRange)`)
with the value's size where the store knows it, so that callers can tell
it from a read that failed; the HTTP and S3 stores return it where the
server shortens such a range (206) or refuses it (416). A store can also have
its own `DeleteDir`, zarr-python's `delete_dir`, which `Overwrite` then
calls to clear the path, as zarr-python does, and its own
`SetIfNotExists`, zarr-python's `set_if_not_exists`, which stores a value
only where its key is absent, in one step. Creating a node stores the
parent groups it creates with it, as zarr-python does, so that a parent
another caller creates at the same time keeps its attributes. `MemoryStore`,
`LocalStore` and `ZipStore` have it; with other stores the key is read
first, which concurrent writers can still race.

**Cancellation.** Every call taking a `context.Context` fails with its
error once it is done, before anything else, even with nothing to do (an
empty selection) and whether or not the store looks at the context. Calls
also stop between steps: before each chunk they read, write or delete, each
key they delete or document they write, and each node `Walk` visits. What
a call canceled part way leaves:

- Writes (`Set` and the like): each chunk holds its old or its new values.
- Creating a node: missing parent groups may exist; the node's own
  documents are written with the one that makes it a node (`zarr.json`,
  `.zarray`, `.zgroup`) last, so it appears only once complete. With
  `Overwrite` the old node's metadata is deleted first (unless the store
  has its own `DeleteDir`), so the old node is gone even if some of its
  chunks remain.
- `Resize` deletes the chunks outside the new shape before storing it, so
  an interrupted shrink keeps the old shape, with fill values where chunks
  were deleted.
- `Append` keeps its new length once it has grown the array: check the
  shape before appending again.
- `ConsolidateMetadata` reads every node before writing anything.

Otherwise, running the call again with a live context finishes it.

## Values

`NDArray` holds an array in C order: fixed-size elements little-endian in
`Data`, variable-length ones in `Strings`. `Values` returns a typed slice
(`[]float32`, `[]int64`, `[]string`, `[]map[string]any` for structs, ...),
`Convert[T]` converts numbers, `Field` extracts a struct field and `Times`
converts datetimes. To build arrays, `FromSlice` takes any Go numeric slice
(named types such as `type Celsius float32` included) and `FromValues` covers
every data type, e.g. `[]time.Time` for datetimes or `[]float64` for bfloat16.
Times and datetime counts convert as NumPy casts between units, rounding down
(before 1970 and with scale factors too); a count beyond int64, or equal to
NaT's, is refused instead of wrapping.

`ReadInto`, `ReadSlice` and `WriteFrom` read and write a region (start and
count) as a Go slice in C order, without an `NDArray`: `ReadInto` copies
each decoded chunk straight into the caller's slice and `WriteFrom` writes
from it without copying it first (on little-endian machines; big-endian ones
copy), so neither allocates a buffer for the region (chunk buffers are still
allocated, except to read uncompressed little-endian chunks, which are copied
from the bytes the store returns), and neither makes a second copy of the
numbers as `Convert` and `FromSlice` do (`BenchmarkTypedSlices` compares them).
The element type must be the array's own, one of the fixed-width numbers
`int8`–`int64`, `uint8`–`uint64`, `float32`, `float64`, `complex64` and
`complex128` (named types such as `type Celsius float32` included), or `int64`
counts for datetimes and timedeltas; anything else is an error, and `Read` with
`Convert` converts.

`Array.StreamChunks` reads a region one chunk or shard at a time. It yields
each intersection in chunk-coordinate order with its absolute start and
an owned `NDArray`, including fill values for missing chunks. Break out
of the loop to stop before the next chunk is read.

## Other storage systems

`NewArray(doc, src, opts)` opens an array from its metadata document and a
`ChunkSource` that returns chunks by grid coordinates (with byte ranges, for
parts of shards and of uncompressed chunks); a `ChunkWriter` makes it writable. This is how
[icechunk-go](https://github.com/solomonsealed/icechunk-go) serves arrays from
Icechunk repositories. A source that can name the versions of a chunk, or whose
chunks never change, can say so with `ReportValue`, which saves requests for
shard indexes (see [Sharding](#features)). One that reports the size of each
chunk saves reading large uncompressed ones whole.

## Limitations

- zstd, gzip, zlib and lzma output differs from the C libraries'
  (interoperable, verified both ways), so chunks using them are not
  byte-identical with zarr-python's.
- The numcodecs `pcodec` and `zfpy` codecs, and v2 object codecs other than
  `vlen-utf8`/`vlen-bytes` (`json2`, `msgpack2`, `pickle`, `vlen-array`), are
  not built in; `RegisterCodec` can add them. (numcodecs 0.17.1 and
  zarr-python 3.4.2 refuse to decode `pickle` by default, as it can run
  arbitrary code.)
- A Zarr v2 array filter after a bytes filter (`delta` after `shuffle`)
  works on the bytes taken as its data type, as numcodecs does, except
  `packbits`, which is refused there.
- A numcodecs filter (`delta`, `fixedscaleoffset`, `astype`) whose `dtype`
  is an integer type of another kind than the data computes on the bytes
  taken as that type, as numcodecs does: `delta` with `"<i4"` on float32
  data differences the bit patterns, which loses nothing. A float, bool or
  other `dtype` of another kind than the data is refused; numcodecs loses
  data through the first two. In Zarr v3, zarr-python 3.4.1 writes the same
  chunks, but reads float data back as the values of its bit patterns.
- A Zarr v2 filter (`delta`, `fixedscaleoffset`, `quantize`, `astype`) whose
  `dtype` has the other byte order than the data that reaches it (behind
  another filter, that filter's output) computes on the elements with their
  bytes reversed, as numcodecs does. That can lose data, as it does in
  numcodecs. `delta` on integers loses nothing without an `astype`. With a
  narrower one the reversed numbers rarely fit: the data is lost without an
  error, or the write fails (see below). Zarr v3 data has no byte order, so
  there the one of a `dtype` is ignored.
- zarr-go up to v0.3.1 ignored the byte order of such a `dtype`. It also gave
  an `astype` or `encode_dtype` without a byte order mark (`"i4"`) the one of
  the data; now it is little-endian, as in numcodecs. zarr-go and numcodecs
  store the mark, so only documents of other programs can lack it. Arrays
  that zarr-go wrote with such a filter read as other values now, as in
  zarr-python. To keep one, copy it with v0.3.1 to a new array whose filters
  have the byte order of the data that reaches them.
- Zarr v3 metadata is written back as it was stored, with the changes made
  to it and the normalizations zarr-python 3.4.2 applies to the fill value,
  `μs` time units, rectilinear grids and the `template` chunk key encoding; zarr-python re-renders all of it,
  so documents other programs wrote in another key order or with other codec
  defaults may be rewritten differently. Zarr v2 `.zarray` documents are
  rewritten as zarr-python writes them.
- A Zarr v3 float fill value that is a NaN other than `"NaN"` (one with a
  payload, such as R's `NA`, or with the sign bit set) is written back as
  its hex bit pattern, as TensorStore does; zarr-python 3.4.2 writes
  `"NaN"`. Hex fill values need two digits per byte (`"0x7fc00001"`) and
  are refused for integers and in Zarr v2, and `rN` fill values must have
  exactly N/8 bytes.
- A `string` fill value stored as an integer, as zarr-python 2 stored them,
  is read and written back as its decimal text (`0` as `"0"`), as
  zarr-python 3.4.2 does. One stored as a float or a boolean, which
  zarr-python reads through Python's `str` (`"1.5"`, `"True"`), is refused.
- In a shard behind a `numcodecs.*` filter, a missing inner chunk holds the
  array's fill value, as in zarr-python. zarr-go up to v0.3.1 took it to
  hold the filtered fill value: where the filter changes that value (such as
  `fixedscaleoffset` with an offset), arrays it wrote with inner chunks left
  out read as other values now, as they always did in zarr-python. Rewriting
  them first, with that version and `WriteEmptyChunks`, stores every inner
  chunk. The old rule still holds where a `scale_offset` or `cast_value`
  behind the filter cannot encode the array's fill value: zarr-python
  refuses such arrays.
- With a signed integer `astype`, `delta` refuses a chunk whose first number
  does not fit it, such as 300 with `"|i1"`, or NaN, and the write fails, as in
  numcodecs. The other numbers are added to the first, so they would usually be
  wrong, too; zarr-go up to v0.3.1 stored such a chunk without an error. The
  first number can be the fill value, if the write leaves out the start of a
  chunk that is not stored yet. The numcodecs filters refuse no other number
  that does not fit. As in numcodecs, later differences, numbers for an
  unsigned `astype` and those that `astype` or `fixedscaleoffset` turn into
  integers are cut off without an error. Unlike numcodecs, zarr-go writes
  unsigned numbers that wrap around and back: 40000 as `"<u2"` with `"<i2"` is
  stored as -25536, which both read as 40000. numcodecs adds up `"<u8"` numbers
  with a signed `astype` in float64, though, and can misread chunks with
  numbers above 2^53, even those it wrote.
- If the `dtype` or `astype` of `delta` is a float, the stored differences are
  added up in the type NumPy promotes the two to, as in numcodecs. zarr-go up
  to v0.3.1 took `astype` and misread arrays such as `"<f8"` ones with
  `"<f4"` differences. Chunks it wrote whole are right and need no rewriting.
  A chunk it changed in part, as an append does, holds the misread values, and
  the right ones are lost. Some arrays that v0.3.1 returned as written now
  read as in numcodecs: numbers that a float `astype` holds exactly can carry
  the rounding errors of the differences, and float data with `"<i8"` or
  `"<u8"` differences can be off after a number above 2^53. With `"<u8"`, each
  stored difference below zero also adds 2^64 to the numbers from there on. A
  first number below zero and the padding of an edge chunk do the same. To
  keep such an array, copy it with v0.3.1 to one without the filter before a
  later version writes to it.
- `quantize` with 5 or more digits on float16 data keeps numbers near zero
  and makes the others infinite. In numcodecs the scale itself is infinite, so
  every number becomes NaN.
- Arrays whose chunk key template gives several chunks the same key
  (`"{0}{1}"`, which zarr-python 3.4.2 creates) are read-only, and Go
  refuses to create them.
- A selection read with `Get`, `Read` or `ReadSlice`, or written by
  broadcasting a smaller value, is held in memory as a whole. One larger
  than 2^47 bytes (2^31 on WebAssembly), half of what the Go runtime can
  allocate, is refused with an error.
- A write fails if a codec cannot hold the size of what it gets. As in
  numcodecs, `numcodecs.lz4` takes chunks of up to 2,113,929,216 bytes and
  blosc up to 2,147,483,631. A string or bytes element has to be smaller than
  4 GiB; numcodecs cuts longer ones off without an error.
- Concurrent writes to the same chunk are not coordinated, as in zarr-python.
- An `Array` keeps the metadata it was opened with, as zarr-python's does,
  and writes chunks by it after another writer has changed the stored
  metadata. The exception is an array whose repair moves chunks
  (`Metadata.RepairPending`): before its first write it reads the stored
  metadata again, and refuses to write if it was deleted or now describes
  other chunks (another shape, data type, grid, chunk key encoding, fill
  value or codecs). Another writer can still change it between that check
  and the chunks written after it.
- Attributes written from Go maps have sorted keys.
- Metadata with arrays or objects nested more than 10,000 levels deep is
  refused with `ErrUnsupported`. (With Python 3.12, zarr-python 3.4.1 stops at
  9,991.)
- A JSON string escape of a lone surrogate (`"\ud800"`, which Python
  keeps) is read as U+FFFD, so attributes holding one are written back
  changed.
- Text to store has to be UTF-8: attributes, dimension names, string elements
  and fill values, other text in metadata, and the paths of nodes in
  consolidated metadata. Other text is refused with `ErrNotUTF8`. Documents of
  other programs that hold such bytes, which zarr-python cannot read, open and
  are written back with U+FFFD in place of each byte.
- `ZipStore` keeps written values in memory until `Close`, which writes the
  archive to a temporary file beside its path and then renames it into
  place, so a file already at the path is unchanged until then. After
  `Close` every call fails with `fs.ErrClosed` (zarr-python reopens the
  archive and keeps later writes).
- `httpstore.New` reads the whole value a server sends when it ignores
  `Range` only up to the end of the range asked for, and no further than
  `MaxIgnoredRange` (64 MiB by default). Past that, and for a suffix or
  open-ended range of a longer value (such as a shard index at its end),
  `Get` fails rather than read the whole value, with an error that is not
  a `*RangeError`.

## Testing

See [Contributing](CONTRIBUTING.md) for the checks and PR workflow.

`./scripts/check` runs the Ubuntu CI checks from any working directory.
It checks formatting and module tidiness, runs vet, and runs the full
Go suite under the race detector, including recorded Python fixtures.

`go test ./...` runs the unit tests, replays the recorded zarr-python
fixtures and runs every fuzz target on its seeds. The live comparison with
zarr-python is described in [consistency](consistency/README.md).

`TestStoreFaults` runs each array and group operation once for every store
call it makes, with that call failing or the context canceled there. The
error must reach the caller, no failure may pass for success, and running
the operation again must give what it gives without failures (except for
`Append`, which keeps its new length when writing fails after it has grown
the array). `TestRejectedOperations` checks that operations refused by
validation, or started with a canceled context, leave every key and value
as it was, and `TestCanceledContext` that every call taking a context
fails with its error when it is canceled beforehand, even with nothing to
do, leaving memory and local stores unchanged. The stores'
own error paths (file permissions, broken archives, HTTP and S3 failures)
have tests of their own.

Fuzz targets cover selections, chunk decoding, metadata and fill value
parsing, Python-compatible JSON, zip archives, chunk key templates, the
ported compressors and the gzip and zlib decoder. To fuzz one locally (one
target per run):

```sh
go test -run '^$' -fuzz '^FuzzParseMetadata$' -fuzztime 5m .
go test -run '^$' -fuzz '^FuzzDecompress$' -fuzztime 5m ./internal/xz
```

The [fuzz workflow](.github/workflows/fuzz.yml) fuzzes every target for 10
minutes each night, continuing from the inputs earlier runs found, and can
be started by hand with another duration; pull requests that change it run
it for a minute per target. When a target fails, the run's
log shows the failure and the input is uploaded as the artifact
`fuzz-<id>`. To reproduce it, unzip the artifact into the repository (it
keeps the `<package>/testdata/fuzz/<target>/` path) and run
`go test -run '<target>/<file>' <package>`. Once it is fixed, give the file
a descriptive name and commit it: it then runs as a seed with every
`go test`.

### Mutation testing

Use Gremlins for a focused local run in a disposable checkout. For a
branch under review, scope the trial to its changes. Keep the tool and
results outside the module.

```sh
tool_dir=$(mktemp -d)
GOBIN="$tool_dir" GOWORK=off GOTOOLCHAIN=auto \
  go install github.com/go-gremlins/gremlins/cmd/gremlins@v0.7.0
GOWORK=off "$tool_dir/gremlins" unleash . --diff origin/main \
  --workers 3 --test-cpu 2 --output "$tool_dir/mutations.json"
```

An initial trial on six comparisons in codec handling, selection indexing,
and metadata repair killed 13 of 14 generated mutations. The survivor was
`stop > start` changed to `stop >= start` in `normalizeSlice`. The
additional equality case still computes zero selected positions for every
valid positive step, so this boundary change is equivalent. Add a
regression test for any survivor that changes observable behavior.

## License

MIT; see [LICENSE](LICENSE), which also holds the licenses of zarr-python and
numcodecs, as parts of zarr-go are ported from them. The Blosc, LZ4 and bzip2
compressors are ports of C code and keep their original BSD and MIT licenses,
in a `LICENSE` file in each package: [internal/blosc](internal/blosc/LICENSE),
[internal/lz4](internal/lz4/LICENSE) and
[internal/bzip2](internal/bzip2/LICENSE). The xz delta and BCJ filters are
ported from liblzma, which is public domain (0BSD since XZ Utils 5.6).

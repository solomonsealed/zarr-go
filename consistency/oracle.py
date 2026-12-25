"""zarr-python oracle for the Go consistency tests.

Reads JSON requests, one per line, from stdin and answers each with one
JSON line on stdout: {"ok": ...result...} or {"error": "...", "type": "..."}.
Binary data travels base64-encoded; array elements in the canonical
little-endian layout the Go package uses (see consistency/README.md).

Run by the Go tests (ZARR_PYTHON=.venv/bin/python go test ./consistency);
it can also be driven by hand:

    echo '{"op": "versions"}' | .venv/bin/python consistency/oracle.py
"""

import base64
import hashlib
import json
import os
import sys
import traceback
import warnings

import numpy as np

warnings.simplefilter("ignore")

import numcodecs  # noqa: E402
import zarr  # noqa: E402
from zarr.core.dtype import get_data_type_from_json  # noqa: E402
from zarr.storage import LocalStore  # noqa: E402

zarr.config.set({"array.rectilinear_chunks": True})


def b64(b: bytes) -> str:
    return base64.b64encode(bytes(b)).decode()


def unb64(s: str) -> bytes:
    return base64.b64decode(s)


# ---------------------------------------------------------------------------
# Data types and the wire format


def le(dt: np.dtype) -> np.dtype:
    """The little-endian (canonical) version of a numpy dtype."""
    if dt.fields is not None:
        return np.dtype([(name, le(dt.fields[name][0])) for name in dt.names])
    if dt.kind in "biufcmMU" and dt.itemsize > 1:
        return dt.newbyteorder("<")
    return dt


def is_variable(dt: np.dtype) -> bool:
    return dt.kind in "OT"


def unwrap(x):
    """The element of nested 0-d arrays (zarr-python returns a single
    variable-length bytes element wrapped in two or three of them)."""
    while isinstance(x, np.ndarray):
        x = x[()]
    return x


def to_wire(arr, as_bytes=None) -> dict:
    arr = np.asarray(arr)
    out = {"shape": list(arr.shape)}
    if is_variable(arr.dtype):
        flat = [unwrap(x) for x in arr.reshape(-1)]
        if as_bytes is None:
            as_bytes = any(isinstance(x, (bytes, bytearray, memoryview)) for x in flat)
        if as_bytes:
            out["bytes"] = [b64(bytes(x)) for x in flat]
        else:
            out["strings"] = [str(x) for x in flat]
        return out
    if arr.dtype.kind in "mM":
        # astype between generic time types keeps the byte order (NumPy),
        # so convert the counts.
        a = np.ascontiguousarray(arr.view(arr.dtype.str[0] + "i8").astype("<i8"))
        out["data"] = b64(a.tobytes())
        return out
    a = np.ascontiguousarray(arr.astype(le(arr.dtype), copy=False))
    out["data"] = b64(a.tobytes())
    return out


def from_wire(w: dict, dt: np.dtype):
    shape = tuple(w["shape"])
    if "strings" in w:
        if dt.kind == "T":
            return np.array(w["strings"], dtype=dt).reshape(shape)
        return np.array(w["strings"], dtype=object).reshape(shape)
    if "bytes" in w:
        a = np.empty(len(w["bytes"]), dtype=object)
        for i, x in enumerate(w["bytes"]):
            a[i] = unb64(x)
        return a.reshape(shape)
    if "data" not in w:  # an empty list of strings or bytes
        if dt.kind == "T":
            return np.array([], dtype=dt).reshape(shape)
        if dt.kind == "O":
            return np.empty(shape, dtype=object)
        raise ValueError("no data")
    raw = unb64(w["data"])
    if dt.kind in "mM":  # see to_wire
        return np.frombuffer(raw, dtype="<i8").astype(dt.str[0] + "i8").view(dt).reshape(shape)
    a = np.frombuffer(raw, dtype=le(dt)).reshape(shape)
    return a.astype(dt)


def fill_scalar(zdtype, fill_json, fmt):
    return zdtype.from_json_scalar(fill_json, zarr_format=fmt)


# ---------------------------------------------------------------------------
# Selections


def dim_item(x):
    if "index" in x:
        return int(x["index"])
    if "slice" in x:
        s = x["slice"]
        return slice(s[0], s[1], s[2])
    if "ints" in x:
        return np.array(x["ints"], dtype=np.int64)
    if "bools" in x:
        return np.array(x["bools"], dtype=bool)
    if "ellipsis" in x:
        return Ellipsis
    raise ValueError(f"bad selector {x}")


def selection(sel: dict):
    kind = sel["kind"]
    if kind in ("orthogonal", "basic", "block"):
        return kind, tuple(dim_item(x) for x in sel.get("items") or [])
    if kind == "coordinate":
        return kind, tuple(np.array(c, dtype=np.int64) for c in sel["coords"])
    if kind == "mask":
        return kind, from_wire(sel["mask"], np.dtype(bool))
    raise ValueError(f"bad selection kind {kind}")


def get(arr, sel):
    kind, s = selection(sel)
    if kind == "orthogonal":
        res = arr.get_orthogonal_selection(s)
    elif kind == "basic":
        res = arr.get_basic_selection(s)
    elif kind == "block":
        res = arr.get_block_selection(s)
    elif kind == "coordinate":
        res = arr.get_coordinate_selection(s)
    else:
        res = arr.get_mask_selection(s)
    # Scalars (basic selections of one element) lose the dtype's padding.
    return np.asarray(res, dtype=arr.dtype)


def put(arr, sel, value):
    kind, s = selection(sel)
    if np.ndim(value) == 0:
        value = value[()]
    if kind == "orthogonal":
        arr.set_orthogonal_selection(s, value)
    elif kind == "basic":
        arr.set_basic_selection(s, value)
    elif kind == "block":
        arr.set_block_selection(s, value)
    elif kind == "coordinate":
        arr.set_coordinate_selection(s, value)
    else:
        arr.set_mask_selection(s, value)


# ---------------------------------------------------------------------------
# Operations


def store_at(path, mode="r"):
    """The store at path: a zip archive (zarr-python's ZipStore) if path
    ends in .zip, else a directory."""
    if path.endswith(".zip"):
        from zarr.storage import ZipStore

        return ZipStore(path, mode=mode)
    return LocalStore(path, read_only=mode == "r")


def consolidated_node(store, path, mode):
    """The node at path as the root group's consolidated metadata describes
    it: a handle opened from that metadata, not from the node's own."""
    root = zarr.open_group(store, mode=mode, use_consolidated=True)
    return root[path] if path else root


def open_array(req):
    config = {"write_empty_chunks": bool(req.get("write_empty_chunks", False))}
    if req.get("consolidated"):
        return consolidated_node(LocalStore(req["store"]), req["path"], "r+").with_config(config)
    return zarr.open_array(LocalStore(req["store"]), path=req.get("path", ""), mode="r+", config=config)


def op_versions(req):
    import ml_dtypes

    try:
        import cast_value_rs  # noqa: F401
        from importlib.metadata import version

        cv = version("cast-value-rs")
    except Exception:
        cv = None
    try:
        from importlib.metadata import version

        zt = version("zarr-template")
    except Exception:
        zt = None
    from importlib.metadata import PackageNotFoundError, version

    installed = {}
    for name in req.get("packages") or []:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return {
        "zarr": zarr.__version__,
        "numcodecs": numcodecs.__version__,
        "numpy": np.__version__,
        "ml_dtypes": ml_dtypes.__version__,
        "cast_value_rs": cv,
        "zarr_template": zt,
        "python": sys.version.split()[0],
        "packages": installed,
    }


def op_create(req):
    c = req["case"]
    fmt = c.get("zarr_format", 3)
    store = LocalStore(req["store"])
    kw = {}
    if fmt == 3:
        zdtype = get_data_type_from_json(c["data_type"], zarr_format=3)
        kw["dtype"] = zdtype
        if "fill_value" in c:
            kw["fill_value"] = fill_scalar(zdtype, c["fill_value"], 3)
        if c.get("filters") is not None:
            kw["filters"] = c["filters"]
        if c.get("serializer") is not None:
            kw["serializer"] = c["serializer"]
        if c.get("compressors") is not None:
            kw["compressors"] = c["compressors"]
        if c.get("shards") is not None:
            kw["shards"] = {"shape": tuple(c["shards"]), "index_location": c.get("index_location", "end")}
        if c.get("dimension_names") is not None:
            kw["dimension_names"] = c["dimension_names"]
        if c.get("chunk_key_encoding") is not None:
            kw["chunk_key_encoding"] = c["chunk_key_encoding"]
    else:
        np_dtype = np.dtype(c["dtype"]) if not isinstance(c["dtype"], list) else np.dtype([tuple(f) for f in c["dtype"]])
        if c["dtype"] == "|O" or c.get("string_type"):
            kind = c.get("string_type", "string")
            from zarr.core.dtype import VariableLengthBytes, VariableLengthUTF8

            kw["dtype"] = VariableLengthUTF8() if kind == "string" else VariableLengthBytes()
            zdtype = kw["dtype"]
        else:
            kw["dtype"] = np_dtype
            zdtype = get_data_type_from_json({"name": c["dtype"], "object_codec_id": None}, zarr_format=2)
        if "fill_value" in c:
            fv = c["fill_value"]
            kw["fill_value"] = None if fv is None else fill_scalar(zdtype, fv, 2)
        if c.get("filters") is not None:
            kw["filters"] = [numcodecs.get_codec(dict(f)) for f in c["filters"]]
        if c.get("compressors") is not None:
            kw["compressors"] = [numcodecs.get_codec(dict(f)) for f in c["compressors"]] or None
        if c.get("order"):
            kw["order"] = c["order"]
        if c.get("chunk_key_encoding") is not None:
            kw["chunk_key_encoding"] = c["chunk_key_encoding"]
    chunks = c.get("chunk_edges") or c["chunks"]
    if c.get("chunk_edges"):
        chunks = [e if e is not None else c["chunks"][i] for i, e in enumerate(c["chunk_edges"])]
    zarr.create_array(
        store,
        name=req.get("path") or None,
        shape=tuple(c["shape"]),
        chunks=chunks if c.get("chunk_edges") else tuple(chunks),
        zarr_format=fmt,
        attributes=c.get("attributes"),
        config={"write_empty_chunks": bool(c.get("write_empty_chunks", False))},
        overwrite=bool(req.get("overwrite", False)),
        **kw,
    )
    return {}


def op_write(req):
    arr = open_array(req)
    put(arr, req["selection"], from_wire(req["data"], arr.dtype))
    return {}


def is_bytes_array(arr) -> bool:
    from zarr.core.dtype import VariableLengthBytes

    return isinstance(arr.metadata.dtype if hasattr(arr.metadata, "dtype") else arr.metadata.data_type, VariableLengthBytes)


def op_read(req):
    arr = open_array(req)
    return to_wire(get(arr, req["selection"]), is_bytes_array(arr))


def op_read_all(req):
    store = store_at(req["store"])
    try:
        if req.get("consolidated"):
            arr = consolidated_node(store, req["path"], "r")
        else:
            arr = zarr.open_array(store, path=req.get("path", ""), mode="r")
        return to_wire(np.asarray(arr[...], dtype=arr.dtype), is_bytes_array(arr))  # 0-d reads are scalars
    finally:
        store.close()


def op_resize(req):
    arr = open_array(req)
    arr.resize(tuple(req["shape"]))
    return {}


def op_append(req):
    arr = open_array(req)
    arr.append(from_wire(req["data"], arr.dtype), axis=req.get("axis", 0))
    return {}


def op_snapshot(req):
    root = req["store"]
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            key = os.path.relpath(p, root).replace(os.sep, "/")
            with open(p, "rb") as fh:
                out[key] = b64(fh.read())
    return out


def op_create_group(req):
    zarr.create_group(
        LocalStore(req["store"]),
        path=req.get("path") or None,
        zarr_format=req.get("zarr_format", 3),
        attributes=req.get("attributes"),
        overwrite=True,
    )
    return {}


def op_consolidate(req):
    zarr.consolidate_metadata(LocalStore(req["store"]), path=req.get("path") or None)
    return {}


def open_node(req, mode):
    if req.get("consolidated"):
        return consolidated_node(LocalStore(req["store"]), req.get("path", ""), mode)
    return zarr.open(LocalStore(req["store"]), path=req.get("path", ""), mode=mode)


def op_documents(req):
    """The documents zarr-python would store for the node it reads at path,
    and whether its metadata awaits a repair that moves chunks."""
    from zarr.core.buffer import default_buffer_prototype

    node = open_node(req, "r")
    docs = node.metadata.to_buffer_dict(default_buffer_prototype())
    return {
        "documents": {k: b64(v.to_bytes()) for k, v in docs.items()},
        "repair_pending": getattr(node.metadata, "_stored_document", None) is not None,
    }


def op_update_attributes(req):
    open_node(req, "r+").update_attributes(req["attributes"])
    return {}


def op_members(req):
    store = store_at(req["store"])
    try:
        g = zarr.open_group(store, path=req.get("path") or None, mode="r", use_consolidated=req.get("use_consolidated"))
        out = {}
        for name, node in g.members(max_depth=None):
            out[name] = {"type": "array" if isinstance(node, zarr.Array) else "group", "attributes": dict(node.attrs)}
        return {"attributes": dict(g.attrs), "members": out}
    finally:
        store.close()


def op_zip_store(req):
    """Write every file of the store directory src into the zip archive dst
    through zarr-python's ZipStore."""
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    src = req["src"]
    store = store_at(req["dst"], mode="w")
    try:
        for dirpath, _, names in sorted(os.walk(src)):
            for name in sorted(names):
                p = os.path.join(dirpath, name)
                with open(p, "rb") as fh:
                    value = default_buffer_prototype().buffer.from_bytes(fh.read())
                sync(store.set(os.path.relpath(p, src).replace(os.sep, "/"), value))
    finally:
        store.close()
    return {}


def numcodec(c):
    if "id" in c:
        return numcodecs.get_codec(dict(c))
    name = c["name"].removeprefix("numcodecs.")
    return numcodecs.get_codec({"id": name, **(c.get("configuration") or {})})


def op_codec_encode(req):
    codec = numcodec(req["codec"])
    data = unb64(req["data"])
    if req.get("dtype"):
        data = np.frombuffer(data, dtype=np.dtype(req["dtype"]))
    out = codec.encode(data)
    return b64(np.asarray(out).tobytes() if not isinstance(out, (bytes, bytearray)) else out)


def op_codec_decode(req):
    codec = numcodec(req["codec"])
    out = codec.decode(unb64(req["data"]))
    if out is None:
        raise RuntimeError("codec returned no data")
    return b64(np.asarray(out).tobytes() if not isinstance(out, (bytes, bytearray)) else out)


def op_cast_value(req):
    """Cast each value with cast-value-rs, which zarr-python's cast_value
    codec runs (reference); null where it refuses the value."""
    import cast_value_rs

    vals = np.frombuffer(unb64(req["values"]), dtype=np.dtype(req["src"]).newbyteorder("<"))

    def cast(a):
        out = cast_value_rs.cast_array(a, target_dtype=req["dst"], rounding_mode=req["rounding"], out_of_range_mode=req.get("out_of_range"))
        return out.astype(out.dtype.newbyteorder("<"))

    try:
        whole = cast(vals)
        return [b64(whole[i : i + 1].tobytes()) for i in range(len(vals))]
    except Exception:
        pass
    res = []
    for i in range(len(vals)):
        try:
            res.append(b64(cast(vals[i : i + 1]).tobytes()))
        except Exception:
            res.append(None)
    return res


def op_datetimes(req):
    """NumPy's casts of times (seconds and nanoseconds from 1970) to
    datetime64 counts in each unit ("NaT" where the cast gives NaT, null
    where NumPy raises OverflowError), and of counts in each unit to
    nanoseconds, or seconds where nanoseconds overflow (null if both do).
    Years and months go to seconds only: NumPy converts them to nanoseconds
    without checking for overflow (677470 years is 1941)."""
    nat = int(np.iinfo(np.int64).min)
    counts = []
    for sec, nsec, unit in req["times"]:
        ns = sec * 1_000_000_000 + nsec
        t = np.datetime64(ns, "ns") if nat < ns < -nat else np.datetime64(sec, "s")
        try:
            c = int(t.astype(f"M8[{unit}]").astype(np.int64))
            counts.append("NaT" if c == nat else c)
        except OverflowError:
            counts.append(None)
    times = []
    for count, unit in req["counts"]:
        res = None
        calendar = unit.lstrip("0123456789") in ("Y", "M")
        for to in ("s",) if calendar else ("ns", "s"):
            try:
                v = int(np.datetime64(count, unit).astype(f"M8[{to}]").astype(np.int64))
            except OverflowError:
                continue
            if v != nat:
                res = [to, v]
                break
        times.append(res)
    return {"counts": counts, "times": times}


def op_ml_dtypes(req):
    """Convert float64 values to an ml_dtypes type and back (reference)."""
    import ml_dtypes

    dt = np.dtype(getattr(ml_dtypes, req["dtype"])) if hasattr(ml_dtypes, req["dtype"]) else np.dtype(req["dtype"])
    vals = np.frombuffer(unb64(req["values"]), dtype="<f8")
    enc = vals.astype(dt)
    raw = enc.view(np.uint8 if dt.itemsize == 1 else np.uint16)
    dec = enc.astype(np.float64)
    return {"bits": b64(raw.astype("<u2" if dt.itemsize == 2 else "u1").tobytes()), "back": b64(dec.astype("<f8").tobytes())}


def op_ml_dtypes_decode(req):
    """Decode bit patterns of an ml_dtypes type to float64 (reference)."""
    import ml_dtypes

    name = req["dtype"]
    dt = np.dtype(getattr(ml_dtypes, name)) if hasattr(ml_dtypes, name) else np.dtype(name)
    raw = np.frombuffer(unb64(req["bits"]), dtype="<u2" if dt.itemsize == 2 else "u1")
    vals = raw.view(dt) if dt.itemsize == raw.dtype.itemsize else raw.astype(dt)
    return {"bits": "", "back": b64(vals.astype(np.float64).astype("<f8").tobytes())}


def ts_open(req):
    import tensorstore as ts

    return ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": os.path.join(req["store"], req.get("path", ""))}}, open=True).result()


def op_ts_write(req):
    """Write a whole array with TensorStore (extension data types)."""
    t = ts_open(req)
    dt = t.dtype.numpy_dtype
    w = req["data"]
    a = np.frombuffer(unb64(w["data"]), dtype=dt).reshape(tuple(w["shape"]))
    t.write(a).result()
    return {}


def op_ts_read(req):
    t = ts_open(req)
    a = np.ascontiguousarray(t.read().result())
    return {"shape": list(a.shape), "data": b64(a.tobytes())}


def _stored_v3(store, path, dt, fill):
    """Opens a little-endian 1-d Zarr v3 array of two elements, stored with
    the given fill value."""
    os.makedirs(os.path.join(store, path))
    doc = {"shape": [2], "data_type": dt, "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
           "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": fill,
           "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "attributes": {}, "zarr_format": 3, "node_type": "array"}
    with open(os.path.join(store, path, "zarr.json"), "w") as f:
        json.dump(doc, f)
    return zarr.open_array(LocalStore(store), path=path, mode="r+")


def op_known_issue(req):
    """Reproduce a zarr-python/numcodecs issue; returns whether it still occurs."""
    from zarr.core.dtype import VariableLengthBytes

    name, store = req["name"], LocalStore(req["store"])
    if name == "vlen_bytes_single_write":
        a = zarr.create_array(store, name="a", shape=(3,), chunks=(3,), dtype=VariableLengthBytes())
        try:
            a[0] = b"x"
            return {"occurs": False}
        except TypeError as e:
            return {"occurs": True, "detail": str(e)}
    if name == "vlen_bytes_nested":
        a = zarr.create_array(store, name="a", shape=(2,), chunks=(1,), shards=(2,), dtype=VariableLengthBytes(), compressors=None)
        v = np.empty(2, dtype=object)
        v[0], v[1] = b"a", b"b"
        a[:] = v
        r, depth = a.get_orthogonal_selection((0,)), 0
        while isinstance(r, np.ndarray):
            r, depth = r[()], depth + 1
        return {"occurs": depth > 1, "detail": f"{depth} nested 0-d arrays"}
    if name == "generic_time_big_endian":
        # Chunks holding only the fill value (NaT) are stored, not deleted.
        a = zarr.create_array(store, name="a", shape=(4,), chunks=(2,), dtype=np.dtype(">m8[2generic]"), zarr_format=2, compressors=None, fill_value=None)
        a[:] = np.array([1, 2, -(2**63), -(2**63)], dtype=">i8").view(">m8[2generic]")
        stored = sorted(k for k in os.listdir(os.path.join(req["store"], "a")) if not k.startswith("."))
        return {"occurs": "1" in stored, "detail": f"chunks stored: {stored}"}
    if name == "template_dimensions":
        # A template must name every coordinate once; "{0}" on a 2-d array
        # gives chunks in the same row the same key.
        a = zarr.create_array(store, name="a", shape=(2, 4), chunks=(1, 2), dtype="i1", compressors=None, chunk_key_encoding={"name": "template", "configuration": {"template": "{0}"}})
        try:
            a[:] = np.arange(8, dtype="i1").reshape(2, 4)
        except ValueError:
            return {"occurs": False}
        got = a[:]
        return {"occurs": True, "detail": str(got.ravel().tolist())}
    if name == "template_ambiguous":
        # "{0}{1}" gives chunks (1, 11) and (11, 1) the key "111": writing
        # one overwrites the other.
        a = zarr.create_array(store, name="a", shape=(12, 12), chunks=(1, 1), dtype="u1", compressors=None, chunk_key_encoding={"name": "template", "configuration": {"template": "{0}{1}"}})
        a[1, 11] = 7
        a[11, 1] = 9
        got = [int(a[1, 11]), int(a[11, 1])]
        return {"occurs": got != [7, 9], "detail": f"(1, 11) and (11, 1) read {got}"}
    if name == "quantize_astype":
        from zarr.codecs.numcodecs import Quantize

        a = zarr.create_array(store, name="a", shape=(4,), chunks=(4,), dtype="f4", filters=[Quantize(digits=1, dtype="<f4", astype="<f2")], compressors=None)
        a[:] = np.arange(4, dtype="f4")
        try:
            a[:]
            return {"occurs": False}
        except ValueError as e:
            return {"occurs": True, "detail": str(e)}
    if name == "bitround_f_order":
        a = zarr.create_array(store, name="a", shape=(4, 3), chunks=(4, 3), dtype="<f4", zarr_format=2, order="F", filters=[numcodecs.BitRound(keepbits=10)], compressors=None)
        x = np.arange(12, dtype="<f4").reshape(4, 3)
        a[:] = x
        return {"occurs": not np.array_equal(a[:], x), "detail": str(a[:].ravel().tolist())}
    if name == "ellipsis_with_array":
        a = zarr.create_array(store, name="a", shape=(3, 3), chunks=(3, 3), dtype="i1")
        try:
            a.get_orthogonal_selection((np.array([0, 2]), Ellipsis))
            return {"occurs": False}
        except ValueError as e:
            return {"occurs": True, "detail": str(e)}
    if name == "overwrite_inside_array":
        # Creating a node with overwrite=True inside an array deletes the
        # array's chunks below that path before refusing to create it.
        a = zarr.create_array(store, name="a", shape=(4,), chunks=(2,), dtype="i2", compressors=None)
        a[:] = np.arange(1, 5, dtype="i2")
        try:
            zarr.create_group(store, path="a/c", overwrite=True)
            refused = "created"
        except Exception as e:
            refused = f"{type(e).__name__}: {e}"
        got = zarr.open_array(store, path="a", mode="r")[:]
        return {"occurs": got.tolist() != [1, 2, 3, 4], "detail": f"{refused}; the array now reads {got.tolist()}"}
    if name == "nan_fill_bits":
        # A NaN fill other than "NaN" goes through a Python float: written
        # back as "NaN", and read without a float16 payload or with a
        # signaling NaN quieted.
        from zarr.core.buffer import default_buffer_prototype

        lost = []
        for dt, fill, u in [("float32", "0x7fc00001", "<u4"), ("float16", "0x7e01", "<u2"), ("float32", "0x7f800001", "<u4")]:
            a = _stored_v3(req["store"], fill, dt, fill)
            read = int(a[:1].view(u)[0])
            written = json.loads(a.metadata.to_buffer_dict(default_buffer_prototype())["zarr.json"].to_bytes())["fill_value"]
            if read != int(fill, 16) or written != fill:
                lost.append(f"{dt} {fill} reads as {read:#x}, is written back as {written!r}")
        return {"occurs": bool(lost), "detail": "; ".join(lost)}
    if name == "hex_fill_width":
        # The digits, not the data type, choose float16, float32 or float64.
        a = _stored_v3(req["store"], "a", "float32", "0x3c00")
        return {"occurs": bool(a.metadata.fill_value == 1.0), "detail": f"fill value {a.metadata.fill_value!r}"}
    if name == "nan_fill_chunks":
        # Any NaN counts as a NaN fill: a chunk of other NaNs is not stored.
        a = _stored_v3(req["store"], "a", "float64", "0x7ff00000000007a2")
        a[:] = np.full(2, np.nan)
        stored = os.path.exists(os.path.join(req["store"], "a", "c", "0"))
        return {"occurs": not stored, "detail": f"reads back as {int(a[:1].view('<u8')[0]):#x}"}
    if name == "sharding_transposed_chunk":
        # The sharding codec's inner chunks are checked against the chunk
        # before the transpose, not against the transposed chunk it splits:
        # (3, 2) is refused for (4, 6) chunks, and (2, 3) is taken, which
        # covers only 6 by 3 of the transposed 6 by 4.
        from zarr.codecs import BytesCodec, ShardingCodec, TransposeCodec

        def create(inner, path):
            return zarr.create_array(store, name=path, shape=(4, 6), chunks=(4, 6), dtype="i2", filters=[TransposeCodec(order=(1, 0))],
                                     serializer=ShardingCodec(chunk_shape=inner, codecs=[BytesCodec()]), compressors=None)

        try:
            create((3, 2), "a")
            refused = "(3, 2) created"
        except ValueError as e:
            refused = f"(3, 2) refused: {e}"
        a = create((2, 3), "b")
        a[:] = np.arange(1, 25, dtype="i2").reshape(4, 6)
        got = a[:]
        return {"occurs": got[3].tolist() != list(range(19, 25)), "detail": f"{refused}; (2, 3) reads row 3 as {got[3].tolist()}"}
    if name == "filtered_shard_lost":
        from zarr.codecs import BytesCodec, ShardingCodec
        from zarr.codecs.numcodecs import Delta

        a = zarr.create_array(store, name="a", shape=(4,), chunks=(4,), dtype="i4", fill_value=5, filters=[Delta(dtype="<i4")],
                              serializer=ShardingCodec(chunk_shape=(2,), codecs=[BytesCodec()]), compressors=None)
        x = np.array([5, 10, 15, 20], dtype="i4")
        a[:] = x
        lost = a[:].tolist()
        # What Go stores: a shard whose index marks both inner chunks missing.
        chunks = os.path.join(req["store"], "a", "c")
        os.makedirs(chunks, exist_ok=True)
        with open(os.path.join(chunks, "0"), "wb") as f:
            f.write(bytes.fromhex("ff" * 32 + "43aba862"))
        if not np.array_equal(a[:], x):
            raise ValueError(f"the shard Go stores reads as {a[:].tolist()}")
        return {"occurs": lost != x.tolist(), "detail": str(lost)}
    if name == "empty_buffers":
        failing = []
        for c in [numcodecs.LZ4(), numcodecs.Zstd(), numcodecs.Blosc()]:
            try:
                c.decode(c.encode(b""))
            except Exception:
                failing.append(type(c).__name__)
        try:
            numcodecs.Fletcher32().encode(b"")
        except Exception:
            failing.append("Fletcher32")
        return {"occurs": bool(failing), "detail": ", ".join(failing)}
    if name == "append_axis":
        # Array.append with a negative axis, an axis past the last, or on a
        # 0-d array writes the data over the array instead of appending it.
        a = zarr.create_array(store, name="a", shape=(2, 3), chunks=(2, 2), dtype="i2", compressors=None)
        a[...] = np.arange(6, dtype="i2").reshape(2, 3)
        a.append(np.full((2, 3), 9, dtype="i2"), axis=-1)
        return {"occurs": a.shape == (2, 3), "detail": f"axis -1: shape {a.shape}, values {a[...].tolist()}"}
    raise ValueError(f"unknown issue {name}")


OPS = {k[3:]: v for k, v in globals().items() if k.startswith("op_")}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("op") == "exit":
                break
            res = {"ok": OPS[req["op"]](req)}
        except Exception as e:  # report every failure to the caller
            res = {"error": f"{type(e).__name__}: {e}", "type": type(e).__name__, "trace": traceback.format_exc(limit=4)}
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

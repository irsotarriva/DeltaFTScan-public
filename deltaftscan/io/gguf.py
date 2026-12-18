"""Strict in-house GGUF v2/v3 reader (``GGUFSource``).

The file is untrusted. Every length, count and offset is checked against the file size
before anything is read or allocated; strings and arrays are capped; unknown value
types and tensor types are rejected. A malformed file raises ``ParseError`` and nothing
else. Non-fatal oddities (trailing bytes, non-zero padding, unknown tensor names...)
are collected in ``warnings``.

Layout (little-endian)::

    magic "GGUF" | version u32 | tensor_count u64 | kv_count u64
    kv_count      x { key: string, value_type: u32, value }
    tensor_count  x { name: string, n_dims: u32, dims: u64[n_dims], type: u32, offset: u64 }
    padding to ``general.alignment`` (default 32)
    tensor data, each tensor at data_start + offset, offsets aligned

Strings are ``u64 length + UTF-8 bytes``. Dimensions are stored reversed relative to
the canonical (PyTorch) order.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.io import names, quant
from deltaftscan.io._mapped import Entry, MappedFile, MappedSource
from deltaftscan.io.source import ParseError, Role, TensorInfo

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
ALIGNMENT_KEY = "general.alignment"
ARCHITECTURE_KEY = "general.architecture"

# Caps. Generous for real models, small enough that a hostile header cannot make the
# reader build huge Python objects.
MAX_KEY_BYTES = 65535
MAX_NAME_BYTES = 1024
MAX_STRING_BYTES = 1 << 24
MAX_ARRAY_ELEMENTS = 1 << 24
MAX_KV_COUNT = 1 << 16
MAX_TENSOR_COUNT = 1 << 20
MAX_DIMS = 4
MAX_ALIGNMENT = 1 << 20

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

T_STRING = 8
T_ARRAY = 9
T_BOOL = 7

#: scalar value type id -> (name, numpy dtype)
_SCALARS: dict[int, tuple[str, np.dtype]] = {
    0: ("uint8", np.dtype("<u1")),
    1: ("int8", np.dtype("<i1")),
    2: ("uint16", np.dtype("<u2")),
    3: ("int16", np.dtype("<i2")),
    4: ("uint32", np.dtype("<u4")),
    5: ("int32", np.dtype("<i4")),
    6: ("float32", np.dtype("<f4")),
    7: ("bool", np.dtype("<u1")),
    10: ("uint64", np.dtype("<u8")),
    11: ("int64", np.dtype("<i8")),
    12: ("float64", np.dtype("<f8")),
}
_TYPE_IDS: dict[str, int] = {name: tid for tid, (name, _) in _SCALARS.items()}
_TYPE_IDS["string"] = T_STRING


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


# ============================================================================ reader


class _Cursor:
    """Bounds-checked sequential reader over a mapped file."""

    def __init__(self, buf: Any, size: int):
        self.buf = buf
        self.size = size
        self.pos = 0

    def need(self, n: int, what: str) -> None:
        if n > self.size - self.pos:
            raise ParseError(
                "truncated",
                f"{what} needs {n} bytes at offset {self.pos}, file has {self.size - self.pos} left",
                offset=self.pos,
            )

    def u32(self, what: str) -> int:
        self.need(4, what)
        (v,) = _U32.unpack_from(self.buf, self.pos)
        self.pos += 4
        return v

    def u64(self, what: str) -> int:
        self.need(8, what)
        (v,) = _U64.unpack_from(self.buf, self.pos)
        self.pos += 8
        return v

    def string_bytes(self, what: str, cap: int) -> bytes:
        start = self.pos
        n = self.u64(what + " length")
        if n > cap:
            raise ParseError("string_too_long", f"{what} declares {n} bytes (cap {cap})", offset=start)
        self.need(n, what)
        data = self.buf[self.pos : self.pos + n]
        self.pos += n
        return data

    def string(self, what: str, cap: int) -> str:
        start = self.pos
        data = self.string_bytes(what, cap)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ParseError("bad_utf8", f"{what} is not valid UTF-8", offset=start) from None


@dataclass(frozen=True)
class _RawTensor:
    name: str
    dims: tuple[int, ...]  # as stored (reversed)
    dtype: str
    offset: int  # relative to the data section
    nbytes: int
    info_offset: int


class GGUFSource(MappedSource):
    """A GGUF file as a ``TensorSource``.

    Extra attributes: ``version``, ``alignment``, ``data_offset`` and ``kv_types``
    (key -> value type name such as ``"uint32"`` or ``"array[string]"``).
    """

    format = "gguf"

    def __init__(self, path: str | os.PathLike[str], *, architecture: str | None = None):
        super().__init__()
        self.path = Path(path)
        self.metadata = {}
        self.warnings = []
        self.kv_types: dict[str, str] = {}
        self.version = 0
        self.alignment = DEFAULT_ALIGNMENT
        self.data_offset = 0
        mapped = MappedFile(self.path)
        self._files.append(mapped)
        try:
            self._parse(mapped, architecture)
        except BaseException:
            self.close()
            raise

    # -- header ---------------------------------------------------------------

    def _parse(self, mapped: MappedFile, architecture: str | None) -> None:
        cur = _Cursor(mapped.map, mapped.size)
        cur.need(4, "magic")
        if cur.buf[0:4] != MAGIC:
            raise ParseError("bad_magic", "file does not start with 'GGUF'", offset=0)
        cur.pos = 4
        version = cur.u32("version")
        if version not in SUPPORTED_VERSIONS:
            if version & 0xFFFF == 0 and version != 0:
                raise ParseError("big_endian", "big-endian GGUF files are not supported", offset=4)
            raise ParseError("unsupported_version", f"GGUF version {version} is not supported", offset=4)
        self.version = version
        tensor_count = cur.u64("tensor count")
        kv_count = cur.u64("kv count")
        left = cur.size - cur.pos
        # Smallest KV: 8 (key length) + 1 (key) + 4 (type) + 1 (value).
        if kv_count > MAX_KV_COUNT or kv_count * 14 > left:
            raise ParseError("bad_count", f"kv count {kv_count} is not plausible", offset=16)
        # Smallest tensor info: 8 + 1 (name) + 4 (n_dims) + 8 (one dim) + 4 (type) + 8 (offset).
        if tensor_count > MAX_TENSOR_COUNT or tensor_count * 33 > left:
            raise ParseError("bad_count", f"tensor count {tensor_count} is not plausible", offset=8)

        for _ in range(kv_count):
            self._read_kv(cur)

        raw = [self._read_tensor_info(cur) for _ in range(tensor_count)]
        seen: set[str] = set()
        for t in raw:
            if t.name in seen:
                raise ParseError("duplicate_tensor", f"tensor name {t.name!r} appears twice", offset=t.info_offset)
            seen.add(t.name)

        self.alignment = self._read_alignment()
        header_end = cur.pos
        self.data_offset = _align(header_end, self.alignment)
        self._check_layout(mapped, raw, header_end)
        self._register(raw, architecture)

    def _read_kv(self, cur: _Cursor) -> None:
        start = cur.pos
        key = cur.string("metadata key", MAX_KEY_BYTES)
        if key == "":
            raise ParseError("bad_key", "empty metadata key", offset=start)
        if key in self.metadata:
            raise ParseError("duplicate_key", f"metadata key {key!r} appears twice", offset=start)
        vtype = cur.u32("value type")
        if vtype == T_ARRAY:
            etype = cur.u32("array element type")
            if etype == T_ARRAY:
                raise ParseError("nested_array", f"key {key!r}: nested arrays are not supported", offset=cur.pos - 4)
            ename = self._type_name(etype, cur.pos - 4)
            count_at = cur.pos
            count = cur.u64("array length")
            if count > MAX_ARRAY_ELEMENTS:
                raise ParseError(
                    "array_too_long",
                    f"key {key!r}: array declares {count} elements (cap {MAX_ARRAY_ELEMENTS})",
                    offset=count_at,
                )
            if etype == T_STRING:
                value: Any = self._read_string_array(cur, key, count)
            else:
                value = self._read_scalars(cur, etype, count, key).tolist()
            self.kv_types[key] = f"array[{ename}]"
        elif vtype == T_STRING:
            value = cur.string(f"value of {key!r}", MAX_STRING_BYTES)
            self.kv_types[key] = "string"
        else:
            self.kv_types[key] = self._type_name(vtype, cur.pos - 4)
            value = self._read_scalars(cur, vtype, 1, key)[0].item()
        self.metadata[key] = value

    @staticmethod
    def _type_name(type_id: int, offset: int) -> str:
        if type_id == T_STRING:
            return "string"
        hit = _SCALARS.get(type_id)
        if hit is None:
            raise ParseError("unknown_value_type", f"unknown metadata value type {type_id}", offset=offset)
        return hit[0]

    @staticmethod
    def _read_scalars(cur: _Cursor, type_id: int, count: int, key: str) -> np.ndarray:
        name, dtype = _SCALARS[type_id]
        nbytes = count * dtype.itemsize
        start = cur.pos
        cur.need(nbytes, f"value of {key!r}")
        # Slicing the map copies the bytes, so the array never pins the mapping.
        arr = np.frombuffer(cur.buf[start : start + nbytes], dtype=dtype)
        cur.pos += nbytes
        if type_id == T_BOOL:
            if count and int(arr.max()) > 1:
                raise ParseError("bad_bool", f"key {key!r}: bool value is not 0 or 1", offset=start)
            arr = arr.astype(np.bool_)
        return arr

    def _read_string_array(self, cur: _Cursor, key: str, count: int) -> list[str]:
        # Hot loop for tokenizer vocabularies (hundreds of thousands of entries).
        start = cur.pos
        cur.need(count * 8, f"string array {key!r}")
        buf, pos, size = cur.buf, cur.pos, cur.size
        unpack = _U64.unpack_from
        chunks: list[bytes] = []
        append = chunks.append
        for _ in range(count):
            if size - pos < 8:
                raise ParseError("truncated", f"string array {key!r} runs past the end of the file", offset=pos)
            (n,) = unpack(buf, pos)
            pos += 8
            if n > MAX_STRING_BYTES:
                raise ParseError("string_too_long", f"key {key!r}: element declares {n} bytes", offset=pos - 8)
            if n > size - pos:
                raise ParseError("truncated", f"string array {key!r} runs past the end of the file", offset=pos)
            append(buf[pos : pos + n])
            pos += n
        cur.pos = pos
        try:
            return [c.decode("utf-8") for c in chunks]
        except UnicodeDecodeError:
            # Tokenizer vocabularies of some models hold raw byte pieces. Keep them
            # (escaped, deterministic) and report it instead of failing the file.
            self._warn("bad_utf8_in_array", f"key {key!r}: some elements are not valid UTF-8", start)
            return [c.decode("utf-8", "backslashreplace") for c in chunks]

    @staticmethod
    def _read_tensor_info(cur: _Cursor) -> _RawTensor:
        start = cur.pos
        name = cur.string("tensor name", MAX_NAME_BYTES)
        if name == "":
            raise ParseError("bad_tensor_name", "empty tensor name", offset=start)
        n_dims = cur.u32("tensor n_dims")
        if not 1 <= n_dims <= MAX_DIMS:
            raise ParseError("bad_dims", f"tensor {name!r} has {n_dims} dimensions", offset=cur.pos - 4)
        dims = tuple(cur.u64("tensor dimension") for _ in range(n_dims))
        type_at = cur.pos
        type_id = cur.u32("tensor type")
        dtype = quant.GGML_TYPE_NAMES.get(type_id)
        if dtype is None:
            raise ParseError("unknown_tensor_type", f"tensor {name!r} has unknown type {type_id}", offset=type_at)
        offset = cur.u64("tensor offset")
        n_elements = 1
        for d in dims:
            if d == 0:
                raise ParseError("bad_dims", f"tensor {name!r} has a zero dimension", offset=start)
            n_elements *= d
        qt = quant.QUANT_TYPES[dtype]
        if dims[0] % qt.block_size != 0:
            raise ParseError(
                "bad_dims",
                f"tensor {name!r}: row length {dims[0]} is not a multiple of the {dtype} block size",
                offset=start,
            )
        # Python integers: no overflow; compared with the file size in _check_layout.
        nbytes = n_elements // qt.block_size * qt.type_size
        return _RawTensor(name, dims, dtype, offset, nbytes, start)

    def _read_alignment(self) -> int:
        if ALIGNMENT_KEY not in self.metadata:
            return DEFAULT_ALIGNMENT
        value = self.metadata[ALIGNMENT_KEY]
        if self.kv_types[ALIGNMENT_KEY] != "uint32":
            raise ParseError("bad_alignment", f"{ALIGNMENT_KEY} must be uint32, is {self.kv_types[ALIGNMENT_KEY]}")
        if value == 0 or value & (value - 1) != 0 or value > MAX_ALIGNMENT:
            raise ParseError("bad_alignment", f"{ALIGNMENT_KEY} = {value} is not a power of two up to {MAX_ALIGNMENT}")
        return value

    # -- data section ---------------------------------------------------------

    def _check_layout(self, mapped: MappedFile, raw: list[_RawTensor], header_end: int) -> None:
        size, align, data = mapped.size, self.alignment, self.data_offset
        if not raw:
            if size > data:
                self._warn("trailing_bytes", f"{size - header_end} bytes after the header, no tensors", header_end)
            elif any(mapped.map[header_end:size]):
                self._warn("nonzero_padding", "padding after the header is not zero", header_end)
            return
        if data > size:
            raise ParseError("truncated", "file ends before the tensor data section", offset=size)
        if any(mapped.map[header_end:data]):
            self._warn("nonzero_padding", "padding between header and tensor data is not zero", header_end)
        data_len = size - data
        for t in raw:
            if t.offset % align != 0:
                raise ParseError(
                    "misaligned", f"tensor {t.name!r}: offset {t.offset} is not a multiple of {align}", offset=t.info_offset
                )
            if t.offset > data_len or t.nbytes > data_len - t.offset:
                raise ParseError(
                    "tensor_out_of_range",
                    f"tensor {t.name!r}: bytes {t.offset}..{t.offset + t.nbytes} lie outside the "
                    f"data section of {data_len} bytes",
                    offset=t.info_offset,
                )
        by_offset = sorted(raw, key=lambda t: t.offset)
        if [t.offset for t in raw] != [t.offset for t in by_offset]:
            self._warn("tensor_order", "tensor data is not stored in tensor-info order")
        expected = 0
        for t in by_offset:
            if t.offset < expected:
                raise ParseError(
                    "tensor_overlap", f"tensor {t.name!r} at offset {t.offset} overlaps the previous tensor", offset=t.info_offset
                )
            self._check_gap(mapped, expected, t.offset, f"before tensor {t.name!r}")
            expected = t.offset + t.nbytes
        end = _align(expected, align)
        if data_len > end:
            self._warn("trailing_bytes", f"{data_len - end} bytes after the last tensor", data + end)
            end = expected  # the padding check below then covers nothing beyond the tensor
        if any(mapped.map[data + expected : data + min(end, data_len)]):
            self._warn("nonzero_padding", "padding after the last tensor is not zero", data + expected)

    def _check_gap(self, mapped: MappedFile, prev_end: int, start: int, where: str) -> None:
        """Bytes between two tensors: at most alignment padding, all zero."""
        if start == prev_end:
            return
        data = self.data_offset
        if start != _align(prev_end, self.alignment):
            self._warn("gap", f"{start - prev_end} unused bytes {where}", data + prev_end)
            return
        if any(mapped.map[data + prev_end : data + start]):
            self._warn("nonzero_padding", f"padding {where} is not zero", data + prev_end)

    def _register(self, raw: list[_RawTensor], architecture: str | None) -> None:
        arch = self.metadata.get(ARCHITECTURE_KEY)
        if not isinstance(arch, str):
            arch = None
            self._warn("no_architecture", f"{ARCHITECTURE_KEY} is missing or not a string")
        self.architecture = architecture if architecture is not None else arch
        arch_known = names.is_known_architecture(self.architecture)
        if self.architecture is not None and not arch_known:
            self._warn("unknown_architecture", f"no name table for architecture {self.architecture!r}; roles not assigned")
        for t in raw:
            mapping = names.from_gguf(self.architecture, t.name)
            if arch_known and not mapping.known:
                self._warn("unknown_tensor_name", f"tensor {t.name!r} is not in the {self.architecture} name table", t.info_offset)
            if mapping.name in self._entries:
                self._warn("name_collision", f"tensor {t.name!r} maps to an existing canonical name; stored name kept", t.info_offset)
                mapping = names.NameMapping(t.name, Role.OTHER, None, False)
                if mapping.name in self._entries:  # stored names are unique, so this is a canonical alias
                    raise ParseError(
                        "name_collision", f"tensor name {t.name!r} equals the canonical name of another tensor", offset=t.info_offset
                    )
            info = TensorInfo(
                name=mapping.name,
                stored_name=t.name,
                role=mapping.role,
                layer=mapping.layer,
                shape=tuple(reversed(t.dims)),
                stored_dtype=t.dtype,
                nbytes=t.nbytes,
            )
            start = self.data_offset + t.offset
            self._entries[mapping.name] = Entry(info, 0, start, start + t.nbytes)


def open_gguf(path: str | os.PathLike[str], *, architecture: str | None = None) -> GGUFSource:
    return GGUFSource(path, architecture=architecture)


@dataclass(frozen=True)
class KV:
    """A metadata value with an explicit GGUF type, e.g. ``KV(7, "uint32")`` or
    ``KV(["a", "b"], "array[string]")``. Type names are those of ``GGUFSource.kv_types``."""

    value: Any
    type: str

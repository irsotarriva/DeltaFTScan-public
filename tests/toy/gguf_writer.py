"""GGUF serialization for synthetic fixtures."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from deltaftscan.io import quant
from deltaftscan.io.gguf import (
    ALIGNMENT_KEY, DEFAULT_ALIGNMENT, MAGIC, T_ARRAY, KV,
    _SCALARS, _TYPE_IDS, _U32, _U64, _align,
)


@dataclass(frozen=True)
class GGUFTensor:
    """One tensor to write.

    ``data`` is float values in canonical (numpy) shape, or a zero-argument callable
    returning them (then ``shape`` is required, so the header can be written first).
    With ``raw=True``, ``data`` is the already encoded bytes and ``shape`` is required.
    """

    name: str
    data: np.ndarray | Callable[[], np.ndarray]
    dtype: str = "F32"
    shape: tuple[int, ...] | None = None
    raw: bool = False

    def canonical_shape(self) -> tuple[int, ...]:
        if self.shape is not None:
            return tuple(int(d) for d in self.shape)
        if callable(self.data) or self.raw:
            raise ValueError(f"tensor {self.name!r}: shape is required for lazy or raw data")
        return tuple(self.data.shape)

    def encoded(self) -> np.ndarray:
        data = self.data() if callable(self.data) else self.data
        if self.raw:
            return np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else data.view(np.uint8).reshape(-1)
        arr = np.asarray(data)
        if tuple(arr.shape) != self.canonical_shape():
            raise ValueError(f"tensor {self.name!r}: data shape {arr.shape} != declared {self.canonical_shape()}")
        return quant.quantize(arr.astype(np.float32, copy=False), self.dtype)


def infer_kv(value: Any) -> KV:
    """Default GGUF type of a Python value (bool, int -> uint32 when it fits, float ->
    float32, str, list/tuple of one of those)."""
    if isinstance(value, KV):
        return value
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("cannot infer the element type of an empty array; use KV(...)")
        return KV(list(value), f"array[{infer_kv(value[0]).type}]")
    return KV(value, _infer_scalar(value))


def _infer_scalar(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        if 0 <= value < 1 << 32:
            return "uint32"
        if -(1 << 31) <= value < 0:
            return "int32"
        return "uint64" if value > 0 else "int64"
    if isinstance(value, (float, np.floating)):
        return "float32"
    if isinstance(value, str):
        return "string"
    raise ValueError(f"cannot store a {type(value).__name__} as a GGUF value")


def _pack_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return _U64.pack(len(data)) + data


def _pack_scalars(values: Any, type_name: str) -> bytes:
    if type_name == "string":
        return b"".join(_pack_string(v) for v in values)
    if type_name not in _TYPE_IDS:
        raise ValueError(f"unknown GGUF value type {type_name!r}")
    return np.asarray(values, dtype=_SCALARS[_TYPE_IDS[type_name]][1]).tobytes()


def _pack_kv(key: str, kv: KV) -> bytes:
    out = _pack_string(key)
    if kv.type.startswith("array[") and kv.type.endswith("]"):
        elem = kv.type[6:-1]
        if elem not in _TYPE_IDS:
            raise ValueError(f"unknown GGUF array element type {elem!r}")
        values = list(kv.value)
        return out + _U32.pack(T_ARRAY) + _U32.pack(_TYPE_IDS[elem]) + _U64.pack(len(values)) + _pack_scalars(values, elem)
    if kv.type not in _TYPE_IDS:
        raise ValueError(f"unknown GGUF value type {kv.type!r}")
    return out + _U32.pack(_TYPE_IDS[kv.type]) + _pack_scalars([kv.value], kv.type)


def build_gguf_header(
    metadata: Mapping[str, Any],
    tensors: Iterable[GGUFTensor],
    *,
    alignment: int = DEFAULT_ALIGNMENT,
    version: int = 3,
) -> tuple[bytes, list[tuple[GGUFTensor, int, int]]]:
    """Header bytes (padded to the data section) and ``(tensor, offset, nbytes)`` per
    tensor, offsets relative to the data section."""
    tensors = list(tensors)
    metadata = dict(metadata)
    if alignment != DEFAULT_ALIGNMENT and ALIGNMENT_KEY not in metadata:
        metadata[ALIGNMENT_KEY] = KV(alignment, "uint32")
    ids = {name: tid for tid, name in quant.GGML_TYPE_NAMES.items()}
    parts = [MAGIC, _U32.pack(version), _U64.pack(len(tensors)), _U64.pack(len(metadata))]
    for key, value in metadata.items():
        parts.append(_pack_kv(key, infer_kv(value)))
    layout: list[tuple[GGUFTensor, int, int]] = []
    offset = 0
    for t in tensors:
        shape = t.canonical_shape()
        n_elements = 1
        for d in shape:
            n_elements *= d
        nbytes = quant.stored_nbytes(t.dtype, n_elements)
        dims = tuple(reversed(shape))
        parts.append(_pack_string(t.name))
        parts.append(_U32.pack(len(dims)))
        parts.extend(_U64.pack(d) for d in dims)
        parts.append(_U32.pack(ids[t.dtype]))
        parts.append(_U64.pack(offset))
        layout.append((t, offset, nbytes))
        offset = _align(offset + nbytes, alignment)
    header = b"".join(parts)
    header += b"\x00" * (_align(len(header), alignment) - len(header))
    return header, layout


def _write_tensor_data(out: BinaryIO, layout: list[tuple[GGUFTensor, int, int]], alignment: int) -> None:
    for t, _, nbytes in layout:
        encoded = t.encoded()
        if encoded.size != nbytes:
            raise ValueError(f"tensor {t.name!r}: encoded size {encoded.size} != expected {nbytes}")
        out.write(memoryview(np.ascontiguousarray(encoded)))
        out.write(b"\x00" * (_align(nbytes, alignment) - nbytes))


def write_gguf(
    path: str | os.PathLike[str],
    metadata: Mapping[str, Any],
    tensors: Iterable[GGUFTensor],
    *,
    alignment: int = DEFAULT_ALIGNMENT,
    version: int = 3,
) -> Path:
    """Write a GGUF file. Tensors are encoded and written one at a time.

    ``metadata`` values are plain Python values (types inferred, see ``infer_kv``) or
    ``KV`` objects. Tensor names are written as given (GGUF names).
    """
    path = Path(path)
    header, layout = build_gguf_header(metadata, tensors, alignment=alignment, version=version)
    with open(path, "wb") as out:
        out.write(header)
        _write_tensor_data(out, layout, alignment)
    return path
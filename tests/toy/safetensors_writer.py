"""Safetensors serialization for synthetic fixtures."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.io import quant
from deltaftscan.io.safetensors import DTYPES, INDEX_NAME, METADATA_KEY, _U64

_NUMPY_TO_NAME = {dt.newbyteorder("="): name for name, dt in DTYPES.items() if dt is not None}


def _encode(name: str, array: np.ndarray, dtype: str | None) -> tuple[str, bytes]:
    arr = np.asarray(array)
    is_float = arr.dtype.kind == "f"
    if dtype is None or not is_float:
        native = arr.dtype.newbyteorder("=")
        if native not in _NUMPY_TO_NAME:
            raise ValueError(f"tensor {name!r}: numpy dtype {arr.dtype} has no safetensors dtype")
        st_name = _NUMPY_TO_NAME[native]
        return st_name, np.ascontiguousarray(arr, dtype=DTYPES[st_name]).tobytes()
    if dtype not in ("F16", "BF16", "F32", "F64"):
        raise ValueError(f"tensor {name!r}: cannot write float data as {dtype}")
    if dtype == "F64":
        return dtype, np.ascontiguousarray(arr, dtype="<f8").tobytes()
    return dtype, quant.quantize(arr.astype(np.float32, copy=False), dtype).tobytes()


def write_safetensors(
    path: str | os.PathLike[str],
    tensors: Mapping[str, np.ndarray],
    *,
    dtype: str | Mapping[str, str] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write one safetensors file, tensors in the given order.

    ``dtype`` (``"F32"``, ``"F16"``, ``"BF16"``, ``"F64"``, or a per-tensor mapping)
    converts floating-point arrays; without it each array keeps its numpy dtype.
    Non-float arrays are always stored as they are.
    """
    path = Path(path)
    header: dict[str, Any] = {}
    if metadata is not None:
        header[METADATA_KEY] = {str(k): str(v) for k, v in metadata.items()}
    blobs: list[bytes] = []
    offset = 0
    for name, array in tensors.items():
        if name == METADATA_KEY:
            raise ValueError(f"{METADATA_KEY} is not a valid tensor name")
        want = dtype if dtype is None or isinstance(dtype, str) else dtype.get(name)
        st_name, blob = _encode(name, array, want)
        header[name] = {
            "dtype": st_name,
            "shape": [int(d) for d in np.shape(array)],
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as out:
        out.write(_U64.pack(len(text)))
        out.write(text)
        for blob in blobs:
            out.write(blob)
    return path


def write_safetensors_index(directory: str | os.PathLike[str], weight_map: Mapping[str, str]) -> Path:
    """Write ``model.safetensors.index.json`` mapping tensor names to shard file names."""
    path = Path(directory) / INDEX_NAME
    index = {"metadata": {"format": "pt"}, "weight_map": dict(weight_map)}
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return path

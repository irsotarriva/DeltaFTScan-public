"""Strict in-house safetensors reader (``SafetensorsSource``).

File layout::

    header_len u64 (little-endian) | JSON header (header_len bytes) | data buffer

The JSON header maps tensor names to ``{"dtype", "shape", "data_offsets": [begin, end]}``
with offsets relative to the data buffer, plus an optional ``"__metadata__"`` object of
string to string. This reader requires the tensor byte ranges to tile the data buffer
exactly (no gaps, overlaps or trailing bytes), sizes to match dtype and shape, and no
duplicate keys. Nothing is ever unpickled; tensor data is memory-mapped.

A source is one file, or a directory holding ``model.safetensors`` or shards listed in
``model.safetensors.index.json``. Sibling ``config.json``, ``generation_config.json``
and ``tokenizer_config.json`` are loaded into ``metadata`` when present.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.io import names, quant
from deltaftscan.io._mapped import Entry, MappedFile, MappedSource
from deltaftscan.io.source import ParseError, TensorInfo

MAX_HEADER_BYTES = 100_000_000  # same limit as the reference implementation
MAX_SIDECAR_BYTES = 16 << 20
MAX_DIMS = 8
METADATA_KEY = "__metadata__"
INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"
SIDECARS = {
    "config": "config.json",
    "generation_config": "generation_config.json",
    "tokenizer_config": "tokenizer_config.json",
}

#: safetensors dtype name -> numpy dtype (None: no numpy equivalent)
DTYPES: dict[str, np.dtype | None] = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "BF16": None,
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}

_U64 = struct.Struct("<Q")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _strict_json(data: bytes, what: str) -> Any:
    """Parse JSON; any failure is a ParseError. Duplicate object keys are rejected."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ParseError("bad_utf8", f"{what} is not valid UTF-8") from None
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates)
    except _DuplicateKey as exc:
        raise ParseError("duplicate_key", f"{what}: key {str(exc)!r} appears twice") from None
    except (ValueError, RecursionError) as exc:
        raise ParseError("bad_json", f"{what} is not valid JSON ({type(exc).__name__})") from None


def _is_int(value: Any) -> bool:
    return type(value) is int


class _Shard:
    """One parsed safetensors file: tensor name -> (dtype, shape, start, end)."""

    def __init__(self, mapped: MappedFile):
        self.mapped = mapped
        self.metadata: dict[str, str] = {}
        self.tensors: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        self._parse()

    def _parse(self) -> None:
        mapped, name = self.mapped, self.mapped.path.name
        size = mapped.size
        if size < 8:
            raise ParseError("truncated", f"{name}: file is shorter than the 8-byte header length", offset=0)
        (header_len,) = _U64.unpack_from(mapped.map, 0)
        if header_len > MAX_HEADER_BYTES:
            raise ParseError("header_too_large", f"{name}: header declares {header_len} bytes", offset=0)
        if header_len > size - 8:
            raise ParseError("truncated", f"{name}: header declares {header_len} bytes, file has {size - 8}", offset=0)
        if header_len < 2 or mapped.map[8:9] != b"{":
            raise ParseError("bad_header", f"{name}: header is not a JSON object", offset=8)
        header = _strict_json(mapped.map[8 : 8 + header_len], f"{name}: header")
        if not isinstance(header, dict):
            raise ParseError("bad_header", f"{name}: header is not a JSON object", offset=8)
        data_start = 8 + header_len
        data_len = size - data_start

        meta = header.pop(METADATA_KEY, None)
        if meta is not None:
            if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
                raise ParseError("bad_metadata", f"{name}: {METADATA_KEY} must map strings to strings")
            self.metadata = meta

        ranges: list[tuple[int, int, str]] = []
        for tname, entry in header.items():
            dtype, shape, begin, end = self._check_entry(name, tname, entry, data_len)
            ranges.append((begin, end, tname))
            self.tensors[tname] = (dtype, shape, data_start + begin, data_start + end)

        # The ranges must tile the data buffer exactly.
        ranges.sort()
        expected = 0
        for begin, end, tname in ranges:
            if begin < expected:
                raise ParseError("tensor_overlap", f"{name}: tensor {tname!r} overlaps the previous tensor")
            if begin > expected:
                raise ParseError("gap", f"{name}: {begin - expected} unused bytes before tensor {tname!r}")
            expected = end
        if expected != data_len:
            raise ParseError(
                "trailing_bytes", f"{name}: {data_len - expected} bytes after the last tensor", offset=data_start + expected
            )
        # File order = offset order.
        self.tensors = {tname: self.tensors[tname] for _, _, tname in ranges}

    @staticmethod
    def _check_entry(fname: str, tname: str, entry: Any, data_len: int) -> tuple[str, tuple[int, ...], int, int]:
        where = f"{fname}: tensor {tname!r}"
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ParseError("bad_tensor_entry", f"{where}: expected exactly dtype, shape and data_offsets")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in DTYPES:
            raise ParseError("unknown_dtype", f"{where}: unknown dtype {str(dtype)[:40]!r}")
        if not isinstance(shape, list) or len(shape) > MAX_DIMS or not all(_is_int(d) and d >= 0 for d in shape):
            raise ParseError("bad_shape", f"{where}: shape must be a short list of non-negative integers")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(_is_int(o) for o in offsets):
            raise ParseError("bad_offsets", f"{where}: data_offsets must be two integers")
        begin, end = offsets
        if not 0 <= begin <= end <= data_len:
            raise ParseError(
                "tensor_out_of_range", f"{where}: bytes {begin}..{end} lie outside the data buffer of {data_len} bytes"
            )
        n_elements = 1
        for d in shape:
            n_elements *= d
        expected = n_elements * quant.QUANT_TYPES[dtype].type_size
        if end - begin != expected:
            raise ParseError("bad_tensor_size", f"{where}: {end - begin} bytes stored, dtype and shape need {expected}")
        return dtype, tuple(shape), begin, end


def _safe_shard_name(name: Any) -> bool:
    return (
        isinstance(name, str)
        and name.endswith(".safetensors")
        and name not in ("", ".", "..")
        and not any(c in name for c in "/\\:\x00")
    )


class SafetensorsSource(MappedSource):
    """A safetensors file or model directory as a ``TensorSource``.

    ``metadata`` keys: ``"__metadata__"`` (per file; for several shards, a dict keyed by
    shard file name under ``"shard_metadata"`` as well), ``"index_metadata"`` when an
    index exists, and ``"config"`` / ``"generation_config"`` / ``"tokenizer_config"``
    for sibling JSON files. ``shard_files`` lists the files read, in order.
    """

    format = "safetensors"

    def __init__(self, path: str | os.PathLike[str], *, architecture: str | None = None):
        super().__init__()
        self.path = Path(path)
        self.metadata = {}
        self.warnings = []
        self.architecture = None
        self.shard_files: list[str] = []
        try:
            self._open(architecture)
        except BaseException:
            self.close()
            raise

    # -- opening --------------------------------------------------------------

    def _open(self, architecture: str | None) -> None:
        try:
            is_dir = self.path.is_dir()
        except OSError as exc:
            raise ParseError("io_error", f"cannot stat {self.path.name}: {exc}") from None
        if is_dir:
            directory = self.path
            shard_names, weight_map = self._plan_directory(directory)
        else:
            directory = self.path.parent
            shard_names, weight_map = [self.path.name], None

        shards: list[_Shard] = []
        for fname in shard_names:
            mapped = MappedFile(directory / fname)
            self._files.append(mapped)
            shards.append(_Shard(mapped))
        self.shard_files = list(shard_names)

        self._load_sidecars(directory)
        config = self.metadata.get("config")
        model_type = config.get("model_type") if isinstance(config, dict) else None
        self.architecture = architecture if architecture is not None else (model_type if isinstance(model_type, str) else None)

        self.metadata[METADATA_KEY] = dict(shards[0].metadata)
        if len(shards) > 1:
            self.metadata["shard_metadata"] = {n: dict(s.metadata) for n, s in zip(shard_names, shards)}

        self._register(shard_names, shards, weight_map)

    def _plan_directory(self, directory: Path) -> tuple[list[str], dict[str, str] | None]:
        index_path = directory / INDEX_NAME
        if index_path.is_file():
            index = _strict_json(self._read_small(index_path), INDEX_NAME)
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ParseError("bad_index", f"{INDEX_NAME}: weight_map is missing or empty")
            for tname, fname in weight_map.items():
                if not _safe_shard_name(fname):
                    raise ParseError("bad_index", f"{INDEX_NAME}: tensor {tname!r} points to an invalid file name")
            meta = index.get("metadata")
            if meta is not None:
                self.metadata["index_metadata"] = meta
            return sorted(set(weight_map.values())), weight_map
        try:
            found = sorted(p.name for p in directory.iterdir() if p.name.endswith(".safetensors") and p.is_file())
        except OSError as exc:
            raise ParseError("io_error", f"cannot list {directory.name}: {exc}") from None
        if not found:
            raise ParseError("no_weights", f"no .safetensors file in directory {directory.name}")
        if SINGLE_NAME in found:
            extra = [n for n in found if n != SINGLE_NAME]
            if extra:
                self._warn("extra_weights", f"{len(extra)} other .safetensors file(s) not read: {', '.join(extra[:5])}")
            return [SINGLE_NAME], None
        return found, None

    @staticmethod
    def _read_small(path: Path) -> bytes:
        try:
            if path.stat().st_size > MAX_SIDECAR_BYTES:
                raise ParseError("file_too_large", f"{path.name} is larger than {MAX_SIDECAR_BYTES} bytes")
            return path.read_bytes()
        except OSError as exc:
            raise ParseError("io_error", f"cannot read {path.name}: {exc}") from None

    def _load_sidecars(self, directory: Path) -> None:
        for key, fname in SIDECARS.items():
            path = directory / fname
            try:
                if not path.is_file():
                    continue
                value = _strict_json(self._read_small(path), fname)
                if not isinstance(value, dict):
                    raise ParseError("bad_json", f"{fname} is not a JSON object")
            except OSError as exc:
                self._warn("bad_sidecar", f"{fname}: {exc}")
            except ParseError as exc:
                self._warn("bad_sidecar", f"{fname} not loaded ({exc.code}: {exc.message})")
            else:
                self.metadata[key] = value

    # -- tensors --------------------------------------------------------------

    def _register(self, shard_names: list[str], shards: list[_Shard], weight_map: dict[str, str] | None) -> None:
        if weight_map is not None:
            stored = {(tname, fname) for fname, shard in zip(shard_names, shards) for tname in shard.tensors}
            declared = set(weight_map.items())
            if stored != declared:
                diff = sorted(stored ^ declared)[:3]
                raise ParseError(
                    "index_mismatch",
                    f"{INDEX_NAME} and the shard headers disagree on {len(stored ^ declared)} entries, e.g. {diff}",
                )
        arch_known = names.is_known_architecture(self.architecture)
        if self.architecture is None:
            self._warn("no_architecture", "no config.json model_type; roles not assigned")
        elif not arch_known:
            self._warn("unknown_architecture", f"no name table for architecture {self.architecture!r}; roles not assigned")
        for index, (fname, shard) in enumerate(zip(shard_names, shards)):
            for tname, (dtype, shape, start, end) in shard.tensors.items():
                if tname in self._entries:
                    raise ParseError("duplicate_tensor", f"tensor {tname!r} appears in more than one shard ({fname})")
                mapping = names.from_hf(self.architecture, tname)
                if arch_known and not mapping.known:
                    self._warn("unknown_tensor_name", f"tensor {tname!r} is not in the {self.architecture} name table")
                info = TensorInfo(
                    name=tname,
                    stored_name=tname,
                    role=mapping.role,
                    layer=mapping.layer,
                    shape=shape,
                    stored_dtype=dtype,
                    nbytes=end - start,
                )
                self._entries[tname] = Entry(info, index, start, end)


def open_safetensors(path: str | os.PathLike[str], *, architecture: str | None = None) -> SafetensorsSource:
    return SafetensorsSource(path, architecture=architecture)

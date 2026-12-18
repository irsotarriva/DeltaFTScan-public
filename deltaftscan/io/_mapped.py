"""Shared part of the memory-mapped readers: file mapping and the TensorSource methods.

Concrete readers parse their header, then register one ``Entry`` per tensor.
"""

from __future__ import annotations

import hashlib
import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.io import quant
from deltaftscan.io.source import ParseError, TensorInfo


@dataclass(frozen=True)
class Entry:
    info: TensorInfo
    #: index into the source's list of mapped files
    file_index: int
    #: absolute byte range in that file
    start: int
    end: int


class MappedFile:
    """A read-only memory map of one file. Raises ParseError if it cannot be mapped."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self._file = open(path, "rb")
        except OSError as exc:
            raise ParseError("io_error", f"cannot open {path.name}: {exc.strerror or exc}") from None
        try:
            self._file.seek(0, 2)
            self.size = self._file.tell()
            if self.size == 0:
                raise ParseError("truncated", f"{path.name} is empty", offset=0)
            self.map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except ParseError:
            self._file.close()
            raise
        except (OSError, ValueError) as exc:
            self._file.close()
            raise ParseError("io_error", f"cannot map {path.name}: {exc}") from None

    def close(self) -> None:
        try:
            self.map.close()
        except BufferError:
            # A caller still holds a view from raw_bytes(); the map is released when
            # that view is garbage-collected.
            pass
        self._file.close()


class MappedSource:
    """TensorSource methods over a list of mapped files and an ordered entry table."""

    path: Path
    format: str
    architecture: str | None
    metadata: dict[str, Any]
    warnings: list[ParseError]

    def __init__(self) -> None:
        self._files: list[MappedFile] = []
        self._entries: dict[str, Entry] = {}

    # -- TensorSource ---------------------------------------------------------

    def tensors(self) -> list[TensorInfo]:
        return [e.info for e in self._entries.values()]

    def info(self, name: str) -> TensorInfo:
        return self._entries[name].info

    def raw_bytes(self, name: str) -> memoryview:
        e = self._entries[name]
        return memoryview(self._files[e.file_index].map)[e.start : e.end]

    def sha256(self, name: str) -> str:
        return hashlib.sha256(self.raw_bytes(name)).hexdigest()

    def load(self, name: str) -> np.ndarray:
        info = self._entries[name].info
        # quant.dequantize always returns a fresh array, never a view of the map.
        return quant.dequantize(self.raw_bytes(name), info.stored_dtype).reshape(info.shape)

    def quant_step(self, name: str) -> np.ndarray | None:
        info = self._entries[name].info
        qt = quant.get_type(info.stored_dtype)
        if qt.is_float or qt.block_size == 1:
            return None
        step = quant.quant_step(self.raw_bytes(name), info.stored_dtype)
        return step.reshape(info.shape)

    def close(self) -> None:
        for f in self._files:
            f.close()

    # -- conveniences ----------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def parameter_count(self) -> int:
        total = 0
        for e in self._entries.values():
            n = 1
            for d in e.info.shape:
                n *= d
            total += n
        return total

    def _warn(self, code: str, message: str, offset: int | None = None) -> None:
        self.warnings.append(ParseError(code, message, offset=offset))

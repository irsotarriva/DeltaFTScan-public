"""File readers. ``open_source`` picks the reader for a path.

Analysis code depends on ``deltaftscan.io.source`` only; this module is the single place
that knows the concrete readers.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

from deltaftscan.io.gguf import GGUFSource
from deltaftscan.io.safetensors import MAX_HEADER_BYTES, SafetensorsSource
from deltaftscan.io.source import ParseError, Role, TensorInfo, TensorSource

__all__ = [
    "GGUFSource",
    "ParseError",
    "Role",
    "SafetensorsSource",
    "TensorInfo",
    "TensorSource",
    "detect_format",
    "open_source",
]


def detect_format(path: str | os.PathLike[str]) -> str:
    """``"gguf"`` or ``"safetensors"``, from the magic bytes (file) or the directory
    contents. Raises ParseError when the path is neither."""
    p = Path(path)
    try:
        if p.is_dir():
            if any(c.name.endswith(".safetensors") and c.is_file() for c in p.iterdir()):
                return "safetensors"
            raise ParseError("unknown_format", f"directory {p.name} holds no .safetensors file")
        with open(p, "rb") as f:
            head = f.read(9)
            f.seek(0, 2)
            size = f.tell()
    except OSError as exc:
        raise ParseError("io_error", f"cannot read {p.name}: {exc.strerror or exc}") from None
    if head[:4] == b"GGUF":
        return "gguf"
    if len(head) == 9 and head[8:9] == b"{":
        (header_len,) = struct.unpack("<Q", head[:8])
        if header_len <= MAX_HEADER_BYTES and header_len <= size - 8:
            return "safetensors"
    raise ParseError("unknown_format", f"{p.name} is neither a GGUF nor a safetensors file", offset=0)


def open_source(path: str | os.PathLike[str], *, architecture: str | None = None) -> TensorSource:
    """Open a model file or directory as a ``TensorSource``.

    A GGUF file, a safetensors file, or a directory with safetensors weights (and
    usually ``config.json``). ``architecture`` overrides the id found in the file.
    Raises ``ParseError`` for anything unreadable or malformed.
    """
    if detect_format(path) == "gguf":
        return GGUFSource(path, architecture=architecture)
    return SafetensorsSource(path, architecture=architecture)

"""Small helpers shared by the Stage 1 checks.

Everything read from a model repository is untrusted. Strings that end up in a finding
are ASCII-escaped and truncated here, JSON side files are read with a size cap and
parsed as JSON only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deltaftscan.io.source import TensorSource
from deltaftscan.report.schema import Confidence, Finding, Severity

STAGE = "static"
MAX_SHOWN_CHARS = 200
#: Cap for JSON side files (tokenizer.json of a 150k vocabulary is about 11 MB).
MAX_JSON_BYTES = 64 << 20

SIDES = ("base", "derivative")


class SideFileError(Exception):
    """A side file could not be read as JSON. ``code`` is short and machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def esc(text: object, limit: int | None = MAX_SHOWN_CHARS) -> str:
    """Printable-ASCII form of an untrusted string: control characters, backslashes
    and non-ASCII become escapes; long text is truncated with a marker."""
    s = text if isinstance(text, str) else str(text)
    cut = limit is not None and len(s) > limit
    if cut:
        s = s[:limit]
    out = s.encode("unicode_escape").decode("ascii")
    return out + f"...[{len(text if isinstance(text, str) else str(text))} chars]" if cut else out


def ascii_safe(text: object) -> str:
    """Printable ASCII without touching backslashes: for paths given by the user and
    for text whose untrusted parts were already passed through ``esc``."""
    return "".join(c if 32 <= ord(c) < 127 else c.encode("unicode_escape").decode("ascii") for c in str(text))


esc_path = ascii_safe


def show(value: Any, limit: int = MAX_SHOWN_CHARS) -> Any:
    """JSON-serialisable, bounded, ASCII-only view of a metadata value for evidence."""
    if isinstance(value, str):
        return esc(value, limit)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else repr(value)
    if isinstance(value, (list, tuple)):
        head = [show(v, limit) for v in value[:8]]
        if len(value) > 8:
            head.append(f"...[{len(value)} items]")
        return head
    if isinstance(value, dict):
        items = list(value.items())
        out = {esc(k, 80): show(v, limit) for k, v in items[:8]}
        if len(items) > 8:
            out["..."] = f"[{len(items)} keys]"
        return out
    return esc(repr(value), limit)


def make_finding(
    fid: str,
    severity: Severity,
    title: str,
    detail: str = "",
    *,
    check: str,
    evidence: dict[str, Any] | None = None,
) -> Finding:
    return Finding(
        id=fid,
        stage=STAGE,
        severity=severity,
        title=title,
        detail=detail,
        method=f"{check}@1",
        confidence=Confidence.EXACT,
        evidence=evidence or {},
    )


def n_params(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def source_dir(source: TensorSource) -> Path | None:
    """Directory whose side files belong to a safetensors source (the reader uses the
    same rule). A GGUF file is self-contained: None."""
    if source.format != "safetensors":
        return None
    path = Path(source.path)
    return path if path.is_dir() else path.parent


def read_json_capped(path: Path, cap: int = MAX_JSON_BYTES) -> Any:
    """Parse a JSON side file. Raises ``SideFileError``; nothing else escapes."""
    try:
        size = path.stat().st_size
        if size > cap:
            raise SideFileError("file_too_large", f"{esc(path.name)} has {size} bytes (cap {cap})")
        data = path.read_bytes()
    except OSError as exc:
        raise SideFileError("io_error", f"cannot read {esc(path.name)}: {exc.strerror or type(exc).__name__}") from None
    try:
        return json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        raise SideFileError("bad_utf8", f"{esc(path.name)} is not valid UTF-8") from None
    except (ValueError, RecursionError) as exc:
        raise SideFileError("bad_json", f"{esc(path.name)} is not valid JSON ({type(exc).__name__})") from None

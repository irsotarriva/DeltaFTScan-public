"""Matched tensors of two sources, one pair at a time.

``open_stream(base, ft)`` matches tensors by canonical name. Each ``TensorPair`` loads
lazily and in row chunks, so at most one chunk of one tensor pair is in memory: the
151,936 x 2,048 embedding (1.2 GB as float32) is read 8,192 rows at a time.

Matrices are viewed as 2-D ``(rows, columns)``: a 1-D tensor is one row, a tensor with
more than two dimensions keeps its first dimension as rows. Rows are contiguous in the
stored bytes of both file formats, and the block grid of a quantized tensor restarts
at every row when the row length is a multiple of the block size (true for every GGUF
matrix); only then is a tensor read in chunks, otherwise it is loaded whole.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from deltaftscan.delta.thresholds import CHUNK_ELEMENTS
from deltaftscan.io import quant
from deltaftscan.io.source import ParseError, Role, TensorInfo, TensorSource


@dataclass(frozen=True)
class Skipped:
    """A tensor that was not compared, and why."""

    name: str
    #: "only_in_base", "only_in_ft", "shape_mismatch", "unsupported_dtype", "scalar",
    #: "tied_duplicate"
    reason: str
    detail: str = ""

    def to_json(self) -> dict[str, str]:
        return {"name": self.name, "reason": self.reason, "detail": self.detail}


@dataclass
class Rows:
    """Rows ``start:stop`` of one tensor of one source."""

    start: int
    stop: int
    #: float32, shape (stop - start, columns)
    values: np.ndarray
    #: per-element quantization step (same shape), None for float storage
    step: np.ndarray | None
    #: stored bytes of exactly these rows; None when the source cannot slice them
    raw: memoryview | None


@dataclass
class PairChunk:
    """The same rows of the base and of the derivative."""

    start: int
    stop: int
    base: np.ndarray
    ft: np.ndarray
    base_step: np.ndarray | None
    ft_step: np.ndarray | None
    base_raw: memoryview | None
    ft_raw: memoryview | None

    def delta(self) -> np.ndarray:
        """``ft - base`` as float32."""
        return self.ft - self.base


def shape2d(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) == 1:
        return 1, shape[0]
    cols = 1
    for d in shape[1:]:
        cols *= d
    return shape[0], cols


def _row_bytes(info: TensorInfo) -> int | None:
    """Stored bytes per row, or None when rows are not whole blocks."""
    _, cols = shape2d(info.shape)
    qt = quant.get_type(info.stored_dtype)
    if cols == 0 or cols % qt.block_size != 0:
        return None
    return cols // qt.block_size * qt.type_size


def rows_per_chunk(info: TensorInfo, max_elements: int = CHUNK_ELEMENTS) -> int:
    """Rows read at once; the whole tensor when its rows cannot be sliced."""
    rows, cols = shape2d(info.shape)
    if rows * cols <= max_elements or _row_bytes(info) is None:
        return max(rows, 1)
    return max(1, max_elements // max(cols, 1))


def iter_rows(source: TensorSource, name: str, max_elements: int = CHUNK_ELEMENTS) -> Iterator[Rows]:
    """Row chunks of one tensor: float32 values, quantization step, stored bytes."""
    info = source.info(name)
    rows, cols = shape2d(info.shape)
    per = rows_per_chunk(info, max_elements)
    row_bytes = _row_bytes(info)
    if per >= rows:
        values = source.load(name).reshape(rows, cols)
        step = source.quant_step(name)
        raw = source.raw_bytes(name) if row_bytes is not None else None
        yield Rows(0, rows, values, None if step is None else step.reshape(rows, cols), raw)
        return
    assert row_bytes is not None
    raw_all = source.raw_bytes(name)
    for start in range(0, rows, per):
        stop = min(rows, start + per)
        raw = raw_all[start * row_bytes : stop * row_bytes]
        values = quant.dequantize(raw, info.stored_dtype).reshape(stop - start, cols)
        step = quant.quant_step(raw, info.stored_dtype)
        yield Rows(start, stop, values, None if step is None else step.reshape(stop - start, cols), raw)


class TensorPair:
    """One tensor present in both sources with the same shape."""

    def __init__(self, base: TensorSource, ft: TensorSource, name: str, max_elements: int = CHUNK_ELEMENTS):
        self.base_source = base
        self.ft_source = ft
        self.name = name
        self.base_info = base.info(name)
        self.ft_info = ft.info(name)
        self.rows, self.cols = shape2d(self.base_info.shape)
        self._max_elements = max_elements
        #: set to read the tensor in one piece whatever its size
        self.force_whole = False

    @property
    def rows_per_chunk(self) -> int:
        if self.force_whole or _row_bytes(self.base_info) is None or _row_bytes(self.ft_info) is None:
            return max(self.rows, 1)
        return min(
            rows_per_chunk(self.base_info, self._max_elements),
            rows_per_chunk(self.ft_info, self._max_elements),
        )

    @property
    def chunked(self) -> bool:
        return self.rows_per_chunk < self.rows

    def chunks(self) -> Iterator[PairChunk]:
        """Matching row chunks of both sides. Each chunk is dropped before the next is
        read, provided the caller does not keep it."""
        per = self.rows_per_chunk
        if per >= self.rows:
            b = next(iter_rows(self.base_source, self.name, self.rows * self.cols + 1))
            f = next(iter_rows(self.ft_source, self.name, self.rows * self.cols + 1))
            yield PairChunk(0, self.rows, b.values, f.values, b.step, f.step, b.raw, f.raw)
            return
        budget = per * self.cols
        for b, f in zip(
            iter_rows(self.base_source, self.name, budget),
            iter_rows(self.ft_source, self.name, budget),
            strict=True,
        ):
            yield PairChunk(b.start, b.stop, b.values, f.values, b.step, f.step, b.raw, f.raw)


class DeltaStream:
    """Matched tensors of ``base`` and ``ft`` in the base's file order."""

    def __init__(self, base: TensorSource, ft: TensorSource, max_elements: int = CHUNK_ELEMENTS):
        self.base = base
        self.ft = ft
        self.max_elements = max_elements
        self.names: list[str] = []
        self.skipped: list[Skipped] = []
        self._match()

    @staticmethod
    def _tied_copy(source: TensorSource) -> dict[str, str]:
        """Output matrices stored with the same bytes as the embedding (tied weights
        written twice): name -> name of the embedding."""
        embed = [t for t in source.tensors() if t.role == Role.EMBED]
        out: dict[str, str] = {}
        for t in source.tensors():
            if t.role == Role.UNEMBED:
                for e in embed:
                    if e.shape == t.shape and e.stored_dtype == t.stored_dtype and source.sha256(e.name) == source.sha256(t.name):
                        out[t.name] = e.name
                        break
        return out

    def _match(self) -> None:
        ft_infos = {t.name: t for t in self.ft.tensors()}
        base_names = set()
        # One parameter stored twice is compared once: an output matrix that is a
        # byte copy of the embedding on both sides adds nothing but a second copy of
        # the embedding's delta (which no recipe looks for in the output matrix).
        tied_base = self._tied_copy(self.base) if any(t.role == Role.UNEMBED for t in ft_infos.values()) else {}
        tied_ft = self._tied_copy(self.ft) if tied_base else {}
        for b in self.base.tensors():
            base_names.add(b.name)
            f = ft_infos.get(b.name)
            if f is not None and tied_base.get(b.name) is not None and tied_ft.get(b.name) == tied_base[b.name]:
                self.skipped.append(
                    Skipped(b.name, "tied_duplicate", f"same bytes as {tied_base[b.name]} on both sides (tied weights stored twice); compared once")
                )
            elif f is None:
                self.skipped.append(Skipped(b.name, "only_in_base", f"{b.stored_dtype} {list(b.shape)}"))
            elif len(b.shape) == 0 or len(f.shape) == 0:
                self.skipped.append(Skipped(b.name, "scalar", "zero-dimensional tensor"))
            elif b.shape != f.shape:
                self.skipped.append(
                    Skipped(b.name, "shape_mismatch", f"base {list(b.shape)}, derivative {list(f.shape)}")
                )
            elif not (quant.can_load(b.stored_dtype) and quant.can_load(f.stored_dtype)):
                self.skipped.append(
                    Skipped(b.name, "unsupported_dtype", f"base {b.stored_dtype}, derivative {f.stored_dtype}")
                )
            else:
                self.names.append(b.name)
        for f in self.ft.tensors():
            if f.name not in base_names:
                self.skipped.append(Skipped(f.name, "only_in_ft", f"{f.stored_dtype} {list(f.shape)}"))

    def pair(self, name: str) -> TensorPair:
        return TensorPair(self.base, self.ft, name, self.max_elements)

    def pairs(self) -> Iterator[TensorPair]:
        for name in self.names:
            yield self.pair(name)

    def __iter__(self) -> Iterator[TensorPair]:
        return self.pairs()


def open_stream(base: TensorSource, ft: TensorSource, max_elements: int = CHUNK_ELEMENTS) -> DeltaStream:
    return DeltaStream(base, ft, max_elements)


def reencoded_share(values: np.ndarray, raw: memoryview | None, dtype: str) -> tuple[int, int] | None:
    """Re-encode ``values`` with ``dtype`` and compare with the stored bytes ``raw``.

    Returns ``(blocks reproduced bit for bit, blocks)``; a block is one quantization
    block (32 values for Q8_0) or one value for float storage. None when the bytes are
    not available or the encoding has no writer.
    """
    if raw is None:
        return None
    qt = quant.get_type(dtype)
    if qt.quantize is None:
        return None
    try:
        again = quant.quantize(values, dtype)
    except ParseError:
        return None
    stored = np.frombuffer(raw, dtype=np.uint8)
    if again.size != stored.size:
        return None
    same = (again.reshape(-1, qt.type_size) == stored.reshape(-1, qt.type_size)).all(axis=1)
    return int(same.sum()), int(same.size)

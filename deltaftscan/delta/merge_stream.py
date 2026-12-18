"""Streaming helper of the merge check: aligned pieces of one tensor across sources.

A *piece* is a whole tensor, or a run of rows of a very large 2-D tensor. All sources
are read for the same piece, used, and released before the next one, so memory is
bounded by one piece times the number of sources.

Kept private to the merge check on purpose (the general delta stream is written
elsewhere); only ``TensorSource`` and ``deltaftscan.io.quant`` are used.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from deltaftscan.delta.merge_constants import CHUNK_ELEMENTS, FLOAT_NOISE_ULP_SD, SKETCH_SIZE
from deltaftscan.io import quant
from deltaftscan.io.source import TensorInfo, TensorSource

#: explicit mantissa bits of the float storage types
_MANTISSA_BITS = {"F64": 52, "F32": 23, "F16": 10, "BF16": 7}


@dataclass(frozen=True)
class Piece:
    """One tensor, or rows ``rows[0]:rows[1]`` of it."""

    name: str
    info: TensorInfo  # of the merged model
    rows: tuple[int, int] | None

    @property
    def label(self) -> str:
        return self.name if self.rows is None else f"{self.name}[rows {self.rows[0]}:{self.rows[1]}]"


@dataclass
class Loaded:
    values: np.ndarray  # float64, piece shape
    #: per-element noise variance (float32, piece shape); None means no noise
    noise_var: np.ndarray | None
    stored_dtype: str
    quantized: bool = False
    noise_energy: float = 0.0  # sum of ``noise_var``

    def unit(self) -> np.ndarray:
        """One unit in the last place per element (meaningful for float storage)."""
        return ulp(self.values, self.stored_dtype)


def n_elements(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def ulp(values: np.ndarray, stored_dtype: str) -> np.ndarray:
    """Unit in the last place of ``values`` as stored in a float type (float64)."""
    bits = _MANTISSA_BITS.get(stored_dtype, 23)
    a = np.abs(values).astype(np.float64)
    tiny = np.finfo(np.float32).tiny
    _, exponent = np.frexp(np.maximum(a, tiny))
    return np.ldexp(1.0, exponent - 1 - bits)


def noise_variance(
    values: np.ndarray, step: np.ndarray | None, stored_dtype: str, *, is_input: bool
) -> np.ndarray | None:
    """Per-element noise variance of stored values (float32), or None for no noise.

    Quantized storage: ``step**2 / 12`` (the file is a rounded copy of the weights
    the merge was made from). Float storage: a float parent or base is taken to be
    exactly what the merge tool read, so it carries no noise; the merged model
    carries the rounding of the merge arithmetic, ``(FLOAT_NOISE_ULP_SD * ulp)**2``.
    """
    if step is not None:
        s = step.astype(np.float32)
        return s * s / np.float32(12.0)
    if is_input:
        return None
    u = (ulp(values, stored_dtype) * FLOAT_NOISE_ULP_SD).astype(np.float32)
    return u * u


def pieces_of(info: TensorInfo, chunk_elements: int = CHUNK_ELEMENTS) -> list[Piece]:
    n = n_elements(info.shape)
    if len(info.shape) != 2 or n <= chunk_elements:
        return [Piece(info.name, info, None)]
    rows, cols = info.shape
    per = max(1, chunk_elements // max(cols, 1))
    return [Piece(info.name, info, (r, min(r + per, rows))) for r in range(0, rows, per)]


def load_piece(source: TensorSource, piece: Piece, *, is_input: bool) -> Loaded:
    """Read one piece from one source as float64 with its noise variance.
    ``is_input``: the source is a parent or the base (see ``noise_variance``)."""
    info = source.info(piece.name)
    if piece.rows is None:
        values = source.load(piece.name)
        step = source.quant_step(piece.name)
    else:
        values, step = _load_rows(source, info, piece.rows)
    values64 = values.astype(np.float64)
    noise = noise_variance(values64, step, info.stored_dtype, is_input=is_input)
    energy = 0.0 if noise is None else float(np.sum(noise, dtype=np.float64))
    return Loaded(values64, noise, info.stored_dtype, step is not None, energy)


def _load_rows(source: TensorSource, info: TensorInfo, rows: tuple[int, int]) -> tuple[np.ndarray, np.ndarray | None]:
    """Rows of a 2-D tensor. Decoded from the stored bytes of those rows when a row
    is a whole number of storage blocks; otherwise the tensor is loaded and sliced."""
    r0, r1 = rows
    cols = info.shape[1]
    qt = quant.QUANT_TYPES.get(info.stored_dtype)
    n = n_elements(info.shape)
    direct = (
        qt is not None
        and qt.dequantize is not None
        and cols % qt.block_size == 0
        and info.nbytes == n // qt.block_size * qt.type_size
    )
    if not direct:
        step = source.quant_step(info.name)
        return source.load(info.name)[r0:r1], None if step is None else step[r0:r1]
    per_row = cols // qt.block_size * qt.type_size
    raw = source.raw_bytes(info.name)[r0 * per_row : r1 * per_row]
    values = quant.dequantize(raw, info.stored_dtype).reshape(r1 - r0, cols)
    step = quant.quant_step(raw, info.stored_dtype)
    return values, None if step is None else step.reshape(r1 - r0, cols)


def sketch_positions(n: int, size: int = SKETCH_SIZE) -> np.ndarray:
    """Evenly spaced flat indices; a function of the element count only, so the same
    positions are sampled from every source."""
    if n <= size:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, size).astype(np.int64)


def sketch(loaded: Loaded) -> tuple[np.ndarray, np.ndarray]:
    """(sampled values, sampled noise variances) of a loaded piece."""
    pos = sketch_positions(loaded.values.size)
    values = loaded.values.reshape(-1)[pos].copy()
    if loaded.noise_var is None:
        return values, np.zeros(len(pos))
    return values, loaded.noise_var.reshape(-1)[pos].astype(np.float64)


@dataclass
class Plan:
    """Which tensors of the merged model can be compared across all sources."""

    fitted: list[TensorInfo]
    #: {"name": ..., "reason": ...} for tensors of the merged model left out
    skipped: list[dict[str, str]]


def make_plan(merged: TensorSource, others: Sequence[tuple[str, TensorSource]]) -> Plan:
    """A tensor is fitted when every other source has it under the same canonical
    name with the same shape and a loadable type."""
    fitted: list[TensorInfo] = []
    skipped: list[dict[str, str]] = []
    for info in merged.tensors():
        reason = "" if quant.can_load(info.stored_dtype) else f"stored type {info.stored_dtype} cannot be loaded"
        for label, src in others:
            if reason:
                break
            try:
                other = src.info(info.name)
            except KeyError:
                reason = f"not present in {label}"
                continue
            if tuple(other.shape) != tuple(info.shape):
                reason = f"shape {tuple(info.shape)} differs from {tuple(other.shape)} in {label}"
            elif not quant.can_load(other.stored_dtype):
                reason = f"stored type {other.stored_dtype} in {label} cannot be loaded"
        if reason:
            skipped.append({"name": info.name, "reason": reason})
        else:
            fitted.append(info)
    return Plan(fitted, skipped)


def iter_pieces(plan: Plan, chunk_elements: int = CHUNK_ELEMENTS) -> Iterator[Piece]:
    for info in plan.fitted:
        yield from pieces_of(info, chunk_elements)

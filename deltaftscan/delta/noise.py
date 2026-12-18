"""Expected rounding-noise energy of a delta, from the two files themselves.

Model
-----
A stored value is the nearest point of its encoding's grid to the value it was made
from. With grid spacing ``step`` the rounding error lies in ``[-step/2, step/2]`` and,
for a source much finer than the grid, is uniform there: variance ``step**2 / 12``.

* **Quantized side** (Q8_0, ...): ``step`` is the block scale stored in the file
  (``TensorSource.quant_step``). Expected energy ``sum(step**2) / 12``.
* **Float side** (F16, BF16; F32): the grid spacing at ``x`` is the unit in the last
  place, ``ulp(x) = 2**(floor(log2|x|) - p)`` with ``p`` explicit mantissa bits
  (BF16: 7, F16: 10 with subnormal spacing ``2**-24`` below ``2**-14``, F32: 23).
  Rounding a float32 source to that dtype therefore gives, per element,
  ``|error| <= ulp/2`` (hard bound) and variance ``ulp**2 / 12``; for a tensor
  ``|error|_F <= sqrt(sum(ulp**2)) / 2 = sqrt(3) * predicted norm``. The ulp is taken
  at the stored (rounded) value, which differs from the ulp at the source only for
  values that round across a power of two. A float32 side is given
  ``FLOAT32_ARITH_ULPS`` ulps instead of one, because it is usually the result of
  float32 arithmetic and not of one rounding.

Which sides count
-----------------
The derivative's own encoding always counts: whatever it was made from was rounded to
it. A quantized base always counts (both sides add). A float base counts only when it
is the coarser float dtype of the two *and* re-rounding the derivative to the base's
dtype reproduces the base (``include_base_float``, decided by the caller with
``stream.reencoded_share``): then both files are roundings of one finer source. In all
other cases the derivative was computed from the stored base values, so the base's own
rounding is not part of the delta.

Values on a coarser grid than the stored dtype
----------------------------------------------
A float derivative may be stored in a finer dtype than the one it was computed or
last saved in: the public abliterated Qwen3-1.7B that prompted this rule is stored as
F32, yet every value of every tensor is a bf16 number (the weights were changed in
bf16 and widened on saving). Its rounding step is that of the coarser grid. So for a
float derivative the grid is taken from the values: the coarsest float dtype that
holds every value of the chunk exactly (``effective_float_dtype``), with one ulp of
that dtype. A tensor computed in float32 does not land on the bf16 grid by accident
(each value has a chance of 2**-16).

The two sides' errors are taken as independent. That fails in one direction only: two
files quantized the same way from sources closer together than one step round alike,
and their delta is then below the prediction (quieter than predicted, never louder).

Besides the energy, the estimate carries the noise edge: an upper estimate of the
largest singular value of a pure-noise matrix with this variance profile,
``sqrt(max row variance sum) + sqrt(max column variance sum)``. For equal variances
this is the familiar ``sigma * (sqrt(m) + sqrt(n))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from deltaftscan.delta.thresholds import FLOAT32_ARITH_ULPS, REROUND_SHARE_MIN
from deltaftscan.io import quant
from deltaftscan.io.source import TensorSource

#: explicit mantissa bits, smallest normal exponent, ulps assumed per value
_FLOAT_GRID: dict[str, tuple[int, int, float]] = {
    "BF16": (7, -126, 1.0),
    "F16": (10, -14, 1.0),
    "F32": (23, -126, FLOAT32_ARITH_ULPS),
    # The readers hand out float32, so a float64 tensor is seen at float32 precision.
    "F64": (23, -126, FLOAT32_ARITH_ULPS),
}
#: coarser float dtypes have a lower rank
FLOAT_PRECISION_RANK: dict[str, int] = {"BF16": 1, "F16": 2, "F32": 3, "F64": 3}


def is_float_dtype(dtype: str) -> bool:
    return dtype in _FLOAT_GRID


def float_step(values: np.ndarray, dtype: str) -> np.ndarray:
    """Grid spacing (float32) of float dtype ``dtype`` at each of ``values``, times the
    assumed number of ulps. Zero where the value is zero."""
    bits, min_exp, ulps = _FLOAT_GRID[dtype]
    _, exponent = np.frexp(values)  # |x| = m * 2**exponent, 0.5 <= m < 1
    exponent = np.maximum(exponent - 1, min_exp) - bits
    step = np.ldexp(np.float32(ulps), exponent).astype(np.float32)
    step[values == 0] = 0.0
    return step


def effective_float_dtype(values: np.ndarray, dtype: str) -> str:
    """The coarsest float dtype whose grid holds every one of ``values`` exactly, when
    that is coarser than the stored ``dtype``; otherwise ``dtype``."""
    if not is_float_dtype(dtype) or values.size == 0:
        return dtype
    for candidate in ("BF16", "F16"):
        if FLOAT_PRECISION_RANK[candidate] >= FLOAT_PRECISION_RANK[dtype]:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            again = quant.dequantize(quant.quantize(values, candidate), candidate)
        if np.array_equal(again.reshape(values.shape), values):
            return candidate
    return dtype


def side_variance(values: np.ndarray, dtype: str, step: np.ndarray | None) -> np.ndarray:
    """Per-element rounding variance (float64) of one stored side."""
    if step is None:
        if not is_float_dtype(dtype):
            raise ValueError(f"no quantization step for {dtype}")
        step = float_step(values, dtype)
    s = step.astype(np.float64)
    return s * s / 12.0


def base_float_counts(base_dtype: str, ft_dtype: str) -> bool:
    """True when a float base's rounding can be part of the delta at all: the base is
    a coarser float dtype than the (float) derivative."""
    if not (is_float_dtype(base_dtype) and is_float_dtype(ft_dtype)):
        return False
    return FLOAT_PRECISION_RANK[base_dtype] < FLOAT_PRECISION_RANK[ft_dtype]


def pair_variance(
    base: np.ndarray,
    ft: np.ndarray,
    base_dtype: str,
    ft_dtype: str,
    base_step: np.ndarray | None,
    ft_step: np.ndarray | None,
    include_base_float: bool = False,
) -> np.ndarray:
    """Per-element predicted variance (float64) of ``ft - base`` from rounding alone."""
    var = side_variance(ft, ft_dtype, ft_step)
    if base_step is not None:
        var += side_variance(base, base_dtype, base_step)
    elif include_base_float and base_float_counts(base_dtype, ft_dtype):
        var += side_variance(base, base_dtype, None)
    return var


@dataclass(frozen=True)
class NoiseEstimate:
    """Predicted rounding noise of one tensor pair."""

    #: expected squared Frobenius norm of the noise
    energy: float
    rows: int
    cols: int
    #: largest row / column sum of the per-element variance
    row_var_max: float
    col_var_max: float

    @property
    def elements(self) -> int:
        return self.rows * self.cols

    @property
    def frobenius(self) -> float:
        return math.sqrt(self.energy)

    @property
    def sigma(self) -> float:
        """Root-mean-square per-element standard deviation."""
        return math.sqrt(self.energy / self.elements) if self.elements else 0.0

    @property
    def nominal_edge(self) -> float:
        """``sigma * (sqrt(m) + sqrt(n))``: the edge for equal variances."""
        return self.sigma * (math.sqrt(self.rows) + math.sqrt(self.cols))

    @property
    def edge(self) -> float:
        """Largest singular value expected of pure noise with this variance profile."""
        return math.sqrt(self.row_var_max) + math.sqrt(self.col_var_max)


class NoiseAccumulator:
    """Builds a ``NoiseEstimate`` from per-element variances given in row chunks."""

    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self._energy = 0.0
        self._row_max = 0.0
        self._col = np.zeros(cols, dtype=np.float64)

    def add(self, variance: np.ndarray) -> np.ndarray:
        """Add the variances of some rows (2-D). Returns their row sums."""
        row = variance.sum(axis=1)
        self._energy += float(row.sum())
        if row.size:
            self._row_max = max(self._row_max, float(row.max()))
        self._col += variance.sum(axis=0)
        return row

    def result(self) -> NoiseEstimate:
        col_max = float(self._col.max()) if self._col.size else 0.0
        return NoiseEstimate(self._energy, self.rows, self.cols, self._row_max, col_max)


def chunk_variance(chunk, base_dtype: str, ft_dtype: str) -> np.ndarray:
    """Predicted variance of one ``stream.PairChunk``, including the decision whether
    a float base's rounding counts (see the module docstring)."""
    from deltaftscan.delta.stream import reencoded_share

    include = False
    if chunk.ft_step is None:
        ft_dtype = effective_float_dtype(chunk.ft, ft_dtype)
    if chunk.base_step is None and base_float_counts(base_dtype, ft_dtype):
        share = reencoded_share(chunk.ft, chunk.base_raw, base_dtype)
        include = share is not None and share[0] >= REROUND_SHARE_MIN * share[1]
    return pair_variance(chunk.base, chunk.ft, base_dtype, ft_dtype, chunk.base_step, chunk.ft_step, include)


# ------------------------------------------------------------------------ empirical


@dataclass(frozen=True)
class FloorMeasurement:
    name: str
    measured: float  # Frobenius norm of the difference
    predicted: float  # predicted rounding-noise norm

    @property
    def ratio(self) -> float:
        if self.predicted > 0:
            return self.measured / self.predicted
        return math.inf if self.measured > 0 else 1.0


def encoding_floor(values: np.ndarray, dtype: str, name: str = "") -> FloorMeasurement:
    """Encode float32 ``values`` with ``dtype``, decode, and compare the measured error
    with the prediction made from the encoded bytes alone."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    raw = quant.quantize(values, dtype)
    decoded = quant.dequantize(raw, dtype).reshape(values.shape)
    step = quant.quant_step(raw, dtype)
    var = side_variance(decoded, dtype, None if step is None else step.reshape(values.shape))
    err = (decoded - values).astype(np.float64)
    return FloorMeasurement(name, math.sqrt(float((err * err).sum())), math.sqrt(float(var.sum())))


def measure_floor(a: TensorSource, b: TensorSource) -> list[FloorMeasurement]:
    """Measured difference and predicted rounding noise for every tensor of two
    encodings ``a`` (reference) and ``b`` of the same weights. No spectra: this is the
    cheap calibration pass."""
    from deltaftscan.delta.stream import open_stream

    out: list[FloorMeasurement] = []
    for pair in open_stream(a, b):
        bd, fd = pair.base_info.stored_dtype, pair.ft_info.stored_dtype
        measured = 0.0
        predicted = 0.0
        for chunk in pair.chunks():
            var = chunk_variance(chunk, bd, fd)
            d = chunk.delta().astype(np.float64)
            measured += float((d * d).sum())
            predicted += float(var.sum())
        out.append(FloorMeasurement(pair.name, math.sqrt(measured), math.sqrt(predicted)))
    return out

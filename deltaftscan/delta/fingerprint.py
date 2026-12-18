"""Descriptive fingerprint of one tensor pair.

For every matched tensor: identity (bit / value), norms, predicted rounding noise and
the ratio to it, the singular values of the delta, rank measures, the number of
singular values above the noise edge, and the top singular vectors kept for the recipe
detectors. For the embedding also the rows that moved far beyond the bulk.

Singular values are the square roots of the eigenvalues of a float64 Gram matrix of
the delta: the smaller one, except that matrices writing to the residual stream use
their output-side Gram matrix (``dW dW^T``; for the embedding, whose rows live in the
residual stream, ``dW^T dW``), because the abliteration detector pools exactly these.
A tensor read in chunks accumulates ``dW^T dW`` chunk by chunk.

Sign convention: in every right singular vector the entry of largest magnitude is
positive, and the left vector follows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deltaftscan.delta import linalg
from deltaftscan.delta.noise import NoiseAccumulator, NoiseEstimate, chunk_variance, is_float_dtype
from deltaftscan.delta.noise import FLOAT_PRECISION_RANK as _RANK
from deltaftscan.delta.stream import PairChunk, TensorPair, reencoded_share
from deltaftscan.delta.thresholds import (
    EDGE_SAFETY,
    EXACT_SHARE_MIN,
    GRAM_REL_FLOOR,
    HEAD_RANK,
    MAX_ROWS_LISTED,
    RESIDUAL_RATIO_MAX,
    ROUND_SIG_DIGITS,
    ROW_NOISE_RATIO_MIN,
    ROW_Z_MIN,
    TOP_SV_REPORTED,
)
from deltaftscan.io.source import Role

_Z_CAP = 1e12


def round_sig(value: float, digits: int = ROUND_SIG_DIGITS) -> float:
    """``value`` rounded to ``digits`` significant digits (non-finite: unchanged)."""
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return value
    return float(f"{value:.{digits - 1}e}")


def rounded(obj: Any, digits: int = ROUND_SIG_DIGITS) -> Any:
    """Copy of a JSON-like structure with every float rounded to ``digits`` significant
    digits and non-finite floats replaced by None. Used before hashing or comparing."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round_sig(v, digits) if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    if isinstance(obj, np.ndarray):
        return [rounded(v, digits) for v in obj.tolist()]
    raise TypeError(f"cannot round {type(obj).__name__}")


@dataclass(frozen=True)
class ExactTest:
    """Re-encoding one side with the other side's scheme, compared bit for bit."""

    #: "base->ft": the base re-encoded with the derivative's scheme reproduces the
    #: derivative's stored blocks. "ft->base": the reverse.
    direction: str
    scheme: str
    blocks: int
    reproduced: int

    @property
    def share(self) -> float:
        return self.reproduced / self.blocks if self.blocks else 1.0

    @property
    def passed(self) -> bool:
        return self.share >= EXACT_SHARE_MIN

    def to_json(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "scheme": self.scheme,
            "blocks": self.blocks,
            "reproduced": self.reproduced,
            "share": self.share,
        }


@dataclass(frozen=True)
class RowOutlier:
    row: int
    norm: float
    #: delta norm of the row / its predicted noise norm
    noise_ratio: float
    #: robust z-score of ``noise_ratio`` among all rows
    z: float

    def to_json(self) -> dict[str, Any]:
        return {"row": self.row, "norm": self.norm, "noise_ratio": self.noise_ratio, "z": self.z}


@dataclass
class TensorFingerprint:
    name: str
    role: Role
    layer: int | None
    shape: tuple[int, ...]
    base_dtype: str
    ft_dtype: str
    #: "bit" (same encoding, same bytes), "value" (same float32 values), "no"
    identical: str
    #: "ok", or "nonfinite" when a side holds NaN / inf (no spectrum then)
    status: str
    base_sha256: str
    ft_sha256: str
    base_energy: float
    delta_energy: float
    noise: NoiseEstimate
    exact: ExactTest | None = None
    #: all singular values of the delta, descending (None for 1-D or skipped spectra)
    singular_values: np.ndarray | None = None
    #: a singular value above this counts as signal: the larger of the noise edge with
    #: its safety factor and the numerical floor of the Gram route
    sv_threshold: float = 0.0
    n_above_edge: int = 0
    n_above_nominal_edge: int = 0
    effective_rank: float = 0.0
    stable_rank: float = 0.0
    #: top singular triplets kept for the detectors (float32 vectors); ``head_sv`` are
    #: their singular values. Empty when nothing is above ``sv_threshold``.
    left: np.ndarray | None = field(default=None, repr=False)
    right: np.ndarray | None = field(default=None, repr=False)
    head_sv: np.ndarray | None = field(default=None, repr=False)
    head_converged: bool = True
    #: which Gram matrix the spectrum came from: "left", "right" or None
    gram_side: str | None = None
    #: residual-stream covariance of this tensor without its head (d x d), handed to
    #: the abliteration detector's pool by ``analyze_delta`` and then dropped
    writer_gram_tail: np.ndarray | None = field(default=None, repr=False)
    row_outliers: list[RowOutlier] = field(default_factory=list)
    n_row_outliers: int = 0

    # ------------------------------------------------------------------ derived

    @property
    def is_matrix(self) -> bool:
        return len(self.shape) >= 2

    @property
    def base_norm(self) -> float:
        return math.sqrt(self.base_energy)

    @property
    def delta_norm(self) -> float:
        return math.sqrt(self.delta_energy)

    @property
    def rel_norm(self) -> float:
        if self.base_energy > 0:
            return self.delta_norm / self.base_norm
        return 0.0 if self.delta_energy == 0 else math.inf

    @property
    def noise_norm(self) -> float:
        return self.noise.frobenius

    @property
    def noise_ratio(self) -> float:
        """``|dW|`` / predicted rounding-noise norm."""
        if self.noise.energy > 0:
            return self.delta_norm / self.noise_norm
        return 0.0 if self.delta_energy == 0 else math.inf

    @property
    def numeric_energy(self) -> float:
        """Energy the Gram route cannot resolve (numerical floor on every value)."""
        if self.singular_values is None or self.singular_values.size == 0:
            return 0.0
        return (GRAM_REL_FLOOR * float(self.singular_values[0])) ** 2 * self.singular_values.size

    @property
    def min_detectable_rank1(self) -> float:
        """Smallest norm of a rank-1 delta that would show as a singular value above
        the noise edge of this tensor."""
        return EDGE_SAFETY * self.noise.edge

    @property
    def min_detectable_dense(self) -> float:
        """Smallest norm of a dense (noise-like) delta that would lift the tensor's
        delta norm above ``RESIDUAL_RATIO_MAX`` x the predicted noise norm."""
        return self.noise_norm * math.sqrt(RESIDUAL_RATIO_MAX**2 - 1.0)

    def to_json(self) -> dict[str, Any]:
        sv = [] if self.singular_values is None else self.singular_values[:TOP_SV_REPORTED].tolist()
        return {
            "name": self.name,
            "role": self.role.value,
            "layer": self.layer,
            "shape": list(self.shape),
            "base_dtype": self.base_dtype,
            "ft_dtype": self.ft_dtype,
            "identical": self.identical,
            "status": self.status,
            "base_sha256": self.base_sha256,
            "ft_sha256": self.ft_sha256,
            "base_norm": self.base_norm,
            "delta_norm": self.delta_norm,
            "rel_norm": self.rel_norm,
            "noise_norm": self.noise_norm,
            "noise_ratio": self.noise_ratio,
            "noise_sigma": self.noise.sigma,
            "noise_edge": self.noise.edge,
            "noise_nominal_edge": self.noise.nominal_edge,
            "sv_threshold": self.sv_threshold,
            "singular_values_top": sv,
            "n_above_edge": self.n_above_edge,
            "n_above_nominal_edge": self.n_above_nominal_edge,
            "effective_rank": self.effective_rank,
            "stable_rank": self.stable_rank,
            "head_converged": self.head_converged,
            "exact": None if self.exact is None else self.exact.to_json(),
            "min_detectable_rank1_norm": self.min_detectable_rank1,
            "min_detectable_dense_norm": self.min_detectable_dense,
            "n_row_outliers": self.n_row_outliers,
            "row_outliers": [r.to_json() for r in self.row_outliers],
        }

    def rounded(self) -> dict[str, Any]:
        """``to_json()`` with floats at ``ROUND_SIG_DIGITS`` significant digits."""
        return rounded(self.to_json())


# ----------------------------------------------------------------------- helpers


def effective_rank(sv: np.ndarray) -> float:
    """Entropy effective rank (Roy and Vetterli): ``exp(H(p))`` with ``p = s / sum(s)``."""
    total = float(sv.sum())
    if total <= 0:
        return 0.0
    p = sv[sv > 0] / total
    return float(math.exp(-float((p * np.log(p)).sum())))


def stable_rank(sv: np.ndarray) -> float:
    """``|A|_F^2 / |A|_2^2``."""
    if sv.size == 0 or sv[0] <= 0:
        return 0.0
    return float((sv * sv).sum() / (sv[0] * sv[0]))


def exact_test_plan(base_dtype: str, ft_dtype: str) -> tuple[str, str] | None:
    """Which side to re-encode: ``(direction, scheme)`` or None when the encodings are
    equally fine and no rounding relation can be tested."""
    base_float, ft_float = is_float_dtype(base_dtype), is_float_dtype(ft_dtype)
    if not ft_float:
        return "base->ft", ft_dtype
    if not base_float:
        return "ft->base", base_dtype
    if _RANK[ft_dtype] < _RANK[base_dtype]:
        return "base->ft", ft_dtype
    if _RANK[base_dtype] < _RANK[ft_dtype]:
        return "ft->base", base_dtype
    return None


def _run_exact(plan: tuple[str, str] | None, chunk: PairChunk) -> tuple[int, int] | None:
    if plan is None:
        return None
    if plan[0] == "base->ft":
        return reencoded_share(chunk.base, chunk.ft_raw, plan[1])
    return reencoded_share(chunk.ft, chunk.base_raw, plan[1])


def find_row_outliers(row_norms: np.ndarray, row_noise_var: np.ndarray) -> tuple[list[RowOutlier], int]:
    """Rows whose delta norm, in units of their own predicted noise norm, lies far
    above the bulk of all rows (robust z-score). Returns the listed rows (largest
    first, at most ``MAX_ROWS_LISTED``) and the count of all outliers."""
    noise = np.sqrt(row_noise_var)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(noise > 0, row_norms / noise, np.where(row_norms > 0, np.inf, 0.0))
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return [], 0
    median = float(np.median(finite))
    spread = 1.4826 * float(np.median(np.abs(finite - median)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(y > median, np.inf, 0.0) if spread == 0 else (y - median) / spread
    hit = np.flatnonzero((z >= ROW_Z_MIN) & (y >= ROW_NOISE_RATIO_MIN))
    order = hit[np.lexsort((hit, -row_norms[hit]))]
    listed = [
        RowOutlier(int(i), float(row_norms[i]), float(min(y[i], _Z_CAP)), float(min(z[i], _Z_CAP)))
        for i in order[:MAX_ROWS_LISTED]
    ]
    return listed, int(hit.size)


def _gram_side(pair: TensorPair) -> str:
    role = pair.base_info.role
    if pair.chunked or role == Role.EMBED:
        return "right"
    if pair.base_info.writes_residual:
        return "left"
    return "left" if pair.rows < pair.cols else "right"


# ------------------------------------------------------------------- fingerprint


def fingerprint_pair(pair: TensorPair, head_rank: int = HEAD_RANK) -> TensorFingerprint:
    """Read one tensor pair (in chunks when large) and compute its fingerprint."""
    bi, fi = pair.base_info, pair.ft_info
    base_sha = pair.base_source.sha256(pair.name)
    ft_sha = pair.ft_source.sha256(pair.name)
    same_encoding = bi.stored_dtype == fi.stored_dtype
    is_matrix = len(bi.shape) >= 2
    if is_matrix and bi.writes_residual and bi.role != Role.EMBED:
        # attn_o / mlp_down need their output-side Gram matrix (d_model x d_model),
        # which cannot be accumulated over row chunks. They are at most
        # d_model x d_ff, far smaller than an embedding: always read whole.
        pair.force_whole = True
    side = _gram_side(pair) if is_matrix else None
    plan = exact_test_plan(bi.stored_dtype, fi.stored_dtype)

    acc = NoiseAccumulator(pair.rows, pair.cols)
    base_energy = 0.0
    delta_energy = 0.0
    value_identical = True
    finite = True
    exact_hits = exact_blocks = 0
    exact_ok = plan is not None
    g: np.ndarray | None = None
    keep_rows = bi.role == Role.EMBED and is_matrix
    row_norms = np.zeros(pair.rows if keep_rows else 0)
    row_var = np.zeros(pair.rows if keep_rows else 0)
    delta_kept: np.ndarray | None = None

    for chunk in pair.chunks():
        if not (np.isfinite(chunk.base).all() and np.isfinite(chunk.ft).all()):
            finite = False
            break
        delta = chunk.delta()
        b64 = chunk.base.astype(np.float64)
        base_energy += float((b64 * b64).sum())
        del b64
        row_sums = acc.add(chunk_variance(chunk, bi.stored_dtype, fi.stored_dtype))
        result = _run_exact(plan, chunk) if exact_ok else None
        if result is None:
            exact_ok = False
        else:
            exact_hits += result[0]
            exact_blocks += result[1]
        if not delta.any():
            continue
        value_identical = False
        d64 = delta.astype(np.float64)
        row_energy = (d64 * d64).sum(axis=1)
        delta_energy += float(row_energy.sum())
        if keep_rows:
            row_norms[chunk.start : chunk.stop] = np.sqrt(row_energy)
            row_var[chunk.start : chunk.stop] = row_sums
        if is_matrix:
            part = d64.T @ d64 if side == "right" else d64 @ d64.T
            g = part if g is None else g + part
            if not pair.chunked:
                delta_kept = d64
        del d64

    noise = acc.result()
    fp = TensorFingerprint(
        name=pair.name,
        role=bi.role,
        layer=bi.layer,
        shape=tuple(bi.shape),
        base_dtype=bi.stored_dtype,
        ft_dtype=fi.stored_dtype,
        identical="no",
        status="ok" if finite else "nonfinite",
        base_sha256=base_sha,
        ft_sha256=ft_sha,
        base_energy=base_energy,
        delta_energy=delta_energy,
        noise=noise,
        gram_side=side,
    )
    if not finite:
        fp.base_energy = fp.delta_energy = 0.0
        return fp
    if same_encoding and base_sha == ft_sha:
        fp.identical = "bit"
    elif value_identical:
        fp.identical = "value"
    if exact_ok and exact_blocks and plan is not None:
        fp.exact = ExactTest(plan[0], plan[1], exact_blocks, exact_hits)
    if keep_rows and not value_identical:
        fp.row_outliers, fp.n_row_outliers = find_row_outliers(row_norms, row_var)
    if g is None or not is_matrix:
        fp.sv_threshold = EDGE_SAFETY * noise.edge
        if is_matrix:
            fp.singular_values = np.zeros(min(pair.rows, pair.cols))
        return fp

    sv = np.sqrt(linalg.eigenvalues_desc(g))
    # Values under the numerical floor of the Gram route are rounding dust of the
    # eigen-solver (they change with the chunking and the BLAS): reported as zero.
    sv[sv <= GRAM_REL_FLOOR * sv[0]] = 0.0
    fp.singular_values = sv
    fp.sv_threshold = max(EDGE_SAFETY * noise.edge, GRAM_REL_FLOOR * float(sv[0]))
    fp.n_above_edge = int((sv > fp.sv_threshold).sum())
    nominal = max(EDGE_SAFETY * noise.nominal_edge, GRAM_REL_FLOOR * float(sv[0]))
    fp.n_above_nominal_edge = int((sv > nominal).sum())
    fp.effective_rank = effective_rank(sv)
    fp.stable_rank = stable_rank(sv)

    k = min(fp.n_above_edge, head_rank, sv.size)
    q, theta, fp.head_converged = linalg.top_eigenvectors(g, k)
    s = np.sqrt(theta)
    keep = s > 0
    q, s = q[:, keep], s[keep]
    if side == "right":
        right = q
        if delta_kept is not None:
            left = delta_kept @ right
        else:
            left = np.concatenate([c.delta().astype(np.float64) @ right for c in pair.chunks()], axis=0)
        left /= s
    else:
        left = q
        assert delta_kept is not None
        right = (delta_kept.T @ left) / s
    linalg.fix_signs(right, left)
    if bi.writes_residual:
        x = right if bi.role == Role.EMBED else left
        if (bi.role == Role.EMBED) == (side == "right"):
            fp.writer_gram_tail = g - (x * (s * s)) @ x.T
    fp.left = left.astype(np.float32)
    fp.right = right.astype(np.float32)
    fp.head_sv = s
    return fp

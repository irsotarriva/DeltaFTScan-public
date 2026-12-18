"""Per-element statistics of a merged delta against its parents' deltas.

Used when no linear combination explains a tensor. Masked merges (TIES, DARE) leave
patterns a linear fit cannot see:

* elements where ``dW_M`` is exactly zero (every parent was dropped there);
* elements where ``dW_M`` is exactly ``c_i * dW_i`` for one parent (only that parent
  survived); the common ratio ``c_i`` is the mode of ``dW_M / dW_i``;
* elements equal to a sum over a subset of parents; with sign election (TIES) all
  members of such a subset have the same sign, with a plain sum (DARE-linear) about
  half of them have mixed signs;
* which elements are dropped: the smallest magnitudes of each parent (TIES trimming)
  or a random subset (DARE).

Exact patterns need float storage; with quantized files only the noise-robust
statistics are filled (slope curve by magnitude rank, residual scaling).

Everything accumulates into one ``ElementStats`` by addition, piece by piece.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from deltaftscan.delta.merge_constants import (
    BOX_FILL_TIES,
    EXACT_RESOLUTION_MAX,
    MAX_SUBSET_PARENTS,
    MIN_ZERO_ELEMENTS,
    MODE_MIN_FRACTION,
    RATIO_BIN,
    RATIO_RANGE,
    SLOPE_BINS,
    SPECTRUM_ITERATIONS,
    SPECTRUM_SEED,
    SPECTRUM_TOP,
)

_QUANTILE_SAMPLE = 1 << 18
_PAIR_MIN_ELEMENTS = 64


@dataclass
class ElementStats:
    k: int
    pieces: int = 0
    n: int = 0  # elements analysed
    n_exact: int = 0  # elements of pieces where exact patterns could be counted
    n_zero: int = 0
    n_single: np.ndarray = field(default=None)  # type: ignore[assignment]
    n_multi_uniform: int = 0
    n_multi_mixed: int = 0
    n_unexplained: int = 0
    energy: float = 0.0
    energy_unexplained: float = 0.0
    # magnitude thresholds read from the zero set
    n_boxed: int = 0  # elements of pieces with enough zeros
    n_box: int = 0  # elements below every parent's threshold
    n_box_zero: int = 0
    n_above: np.ndarray = field(default=None)  # type: ignore[assignment]
    # elements where all parents have one sign (no sign election possible)
    n_same_zero: int = 0
    n_same_single: np.ndarray = field(default=None)  # type: ignore[assignment]
    # single-parent ratio c_i
    found_n: np.ndarray = field(default=None)  # type: ignore[assignment]
    scale_sum: np.ndarray = field(default=None)  # type: ignore[assignment]
    scale_sq: np.ndarray = field(default=None)  # type: ignore[assignment]
    normalised_n: int = 0  # elements of pieces reproduced only with per-element normalisation
    rel_weight_sum: np.ndarray = field(default=None)  # type: ignore[assignment]
    n_sign: int = 0
    n_sign_agree: int = 0
    slope_num: np.ndarray = field(default=None)  # type: ignore[assignment]
    slope_den: np.ndarray = field(default=None)  # type: ignore[assignment]
    #: n, sum r^2, sum v, sum r^2 v, sum r^4, sum v^2 (r residual, v = sum a_i^2 dW_i^2)
    scaling: np.ndarray = field(default=None)  # type: ignore[assignment]
    per_piece: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        k = self.k
        for name in ("n_single", "n_above", "n_same_single", "found_n"):
            setattr(self, name, np.zeros(k, dtype=np.int64))
        for name in ("scale_sum", "scale_sq", "rel_weight_sum"):
            setattr(self, name, np.zeros(k))
        self.slope_num = np.zeros((k, SLOPE_BINS))
        self.slope_den = np.zeros((k, SLOPE_BINS))
        self.scaling = np.zeros(6)


def _ratio_mode(dm: np.ndarray, dp: np.ndarray, nonzero: np.ndarray, tol: np.ndarray) -> float | None:
    """The ratio ``c`` shared exactly by many elements ``dm = c * dp``, or None."""
    a = np.abs(dp)
    use = nonzero & (a > 0)
    n_use = int(use.sum())
    if n_use < _PAIR_MIN_ELEMENTS:
        return None
    med = float(np.median(a[use]))
    large = use & (a >= med)
    r = dm[large] / dp[large]
    r = r[np.abs(r) < RATIO_RANGE]
    if r.size < _PAIR_MIN_ELEMENTS:
        return None
    idx = ((r + RATIO_RANGE) / RATIO_BIN).astype(np.int64)
    counts = np.bincount(idx)
    peak = int(np.argmax(counts))
    near = r[(idx >= peak - 1) & (idx <= peak + 1)]
    if near.size < MODE_MIN_FRACTION * r.size:
        return None
    c = float(np.median(near))
    n_nonzero = int(nonzero.sum())
    for _ in range(2):
        match = nonzero & (np.abs(dm - c * dp) <= tol * (1.0 + abs(c)))
        if int(match.sum()) < MODE_MIN_FRACTION * n_nonzero:
            return None
        big = match & (a >= med)
        if not big.any():
            return None
        c = float(np.median(dm[big] / dp[big]))
    return c


def _match_multi(
    dm: np.ndarray,
    dps: Sequence[np.ndarray],
    found: Sequence[int],
    coefs: Callable[[tuple[int, ...]], list[float]],
    explained: np.ndarray,
    tol: np.ndarray,
) -> tuple[int, int, np.ndarray]:
    """Elements equal to a combination over a subset of two or more parents.
    Returns (same-sign count, mixed-sign count, updated explained mask)."""
    explained = explained.copy()
    uniform = mixed = 0
    for size in range(2, len(found) + 1):
        for subset in combinations(found, size):
            cs = coefs(subset)
            pred = sum(c * dps[i] for c, i in zip(cs, subset, strict=True))
            slack = 1.0 + sum(abs(c) for c in cs)
            match = ~explained & (np.abs(dm - pred) <= tol * slack)
            n_match = int(match.sum())
            if n_match == 0:
                continue
            first = np.sign(dps[subset[0]][match])
            same = np.ones(n_match, dtype=bool)
            for i in subset[1:]:
                same &= np.sign(dps[i][match]) == first
            n_same = int(same.sum())
            uniform += n_same
            mixed += n_match - n_same
            explained |= match
    return uniform, mixed, explained


def _relative_weights(
    dm: np.ndarray,
    xs: dict[int, np.ndarray],
    found: Sequence[int],
    explained: np.ndarray,
    tol: np.ndarray,
) -> dict[int, float] | None:
    """Weights relative to the first found parent, for merges that divide by the sum
    of the surviving parents' weights. ``xs[i]`` is parent i's single-survivor value
    ``c_i * dW_i``. Where exactly parents 0 and j survive, the merged value is
    ``lam * x_0 + (1 - lam) * x_j``; ``lam`` is the mode of ``(dm - x_j) / (x_0 - x_j)``
    over the elements not yet reproduced."""
    first = found[0]
    rel = {first: 1.0}
    todo = ~explained
    for j in found[1:]:
        lam = _ratio_mode(dm - xs[j], xs[first] - xs[j], todo, tol * 3.0)
        if lam is None or not (1e-3 < lam < 1.0 - 1e-3):
            return None
        rel[j] = (1.0 - lam) / lam
    return rel


def _slope_curve(stats: ElementStats, dm: np.ndarray, dps: Sequence[np.ndarray]) -> None:
    inner = np.linspace(0.0, 1.0, SLOPE_BINS + 1)[1:-1]
    for i, dp in enumerate(dps):
        a = np.abs(dp)
        if not a.any():
            continue
        sample = a[:: max(1, a.size // _QUANTILE_SAMPLE)]
        edges = np.quantile(sample, inner)
        b = np.searchsorted(edges, a, side="right")
        stats.slope_num[i] += np.bincount(b, weights=dm * dp, minlength=SLOPE_BINS)[:SLOPE_BINS]
        stats.slope_den[i] += np.bincount(b, weights=dp * dp, minlength=SLOPE_BINS)[:SLOPE_BINS]


def analyse_piece(
    stats: ElementStats,
    *,
    label: str,
    layer: int | None,
    dm: np.ndarray,
    dps: Sequence[np.ndarray],
    tol: np.ndarray | None,
    resid: np.ndarray,
    alpha: np.ndarray,
) -> None:
    """Add one piece. ``tol`` is the per-element tolerance for "equal", or None when
    a source is quantized (exact patterns are then not counted)."""
    k = len(dps)
    dm = dm.reshape(-1)
    dps = [d.reshape(-1) for d in dps]
    n = dm.size
    stats.pieces += 1
    stats.n += n
    _slope_curve(stats, dm, dps)

    r2 = resid.reshape(-1) ** 2
    v = sum(float(alpha[i]) ** 2 * dps[i] ** 2 for i in range(k))
    stats.scaling += np.array([n, r2.sum(), v.sum(), float(r2 @ v), float(r2 @ r2), float(v @ v)])

    if tol is None:
        return
    tol = tol.reshape(-1)
    energy = float(dm @ dm)
    rms = np.sqrt(energy / n)
    if rms == 0.0 or float(np.median(tol)) > EXACT_RESOLUTION_MAX * rms:
        return
    stats.n_exact += n
    stats.energy += energy

    zero = np.abs(dm) <= tol
    nonzero = ~zero
    n_zero = int(zero.sum())
    stats.n_zero += n_zero
    scales: list[float | None] = [_ratio_mode(dm, dp, nonzero, tol) for dp in dps]
    found = [i for i in range(k) if scales[i] is not None][:MAX_SUBSET_PARENTS]

    theta: list[float | None] = [None] * k
    if n_zero >= MIN_ZERO_ELEMENTS:
        for i in found:
            theta[i] = float(np.abs(dps[i][zero]).max())

    explained = zero.copy()
    singles: dict[int, np.ndarray] = {}
    for i in found:
        c = scales[i]
        m = ~explained & (np.abs(dm - c * dps[i]) <= tol * (1.0 + abs(c)))
        singles[i] = m
        explained |= m

    normalised = False
    rel: dict[int, float] | None = None
    uniform = mixed = 0
    after = explained
    if len(found) >= 2:
        uniform, mixed, after = _match_multi(dm, dps, found, lambda s: [scales[i] for i in s], explained, tol)
        left = int((~explained).sum())
        if left and (uniform + mixed) < 0.5 * left:
            xs = {i: scales[i] * dps[i] for i in found}
            scale_tol = tol * (1.0 + max(abs(scales[i]) for i in found))
            rel = _relative_weights(dm, xs, found, explained, scale_tol)
            if rel is not None:
                u2, m2, after2 = _match_multi(
                    dm,
                    dps,
                    found,
                    lambda s: [scales[i] * rel[i] / sum(rel[j] for j in s) for i in s],
                    explained,
                    tol,
                )
                if u2 + m2 > uniform + mixed:
                    uniform, mixed, after, normalised = u2, m2, after2, True
    explained = after

    for i in found:
        stats.n_single[i] += int(singles[i].sum())
        stats.found_n[i] += n
        stats.scale_sum[i] += scales[i] * n
        stats.scale_sq[i] += scales[i] ** 2 * n
    stats.n_multi_uniform += uniform
    stats.n_multi_mixed += mixed
    unexplained = ~explained
    stats.n_unexplained += int(unexplained.sum())
    stats.energy_unexplained += float(dm[unexplained] @ dm[unexplained])
    if normalised and rel is not None:
        stats.normalised_n += n
        total = sum(rel.values())
        for i, w in rel.items():
            stats.rel_weight_sum[i] += w / total * n

    if found:
        trimmed = False
        if n_zero >= MIN_ZERO_ELEMENTS:
            box = np.ones(n, dtype=bool)
            for i in found:
                a = np.abs(dps[i])
                box &= a <= theta[i]
                stats.n_above[i] += int((a > theta[i]).sum())
            stats.n_boxed += n
            stats.n_box += int(box.sum())
            stats.n_box_zero += int((box & zero).sum())
            # thresholds mean something only when the zeros are the elements below them
            trimmed = int((box & zero).sum()) >= BOX_FILL_TIES * int(box.sum())
        first = np.sign(dps[found[0]])
        same = first != 0
        for i in found[1:]:
            same &= np.sign(dps[i]) == first
        stats.n_same_zero += int((zero & same).sum())
        for i in found:
            stats.n_same_single[i] += int((singles[i] & same).sum())
        elected = np.zeros(n)
        for i in found:
            keep = np.abs(dps[i]) > theta[i] if trimmed else True
            elected += np.where(keep, scales[i] * dps[i], 0.0)
        stats.n_sign += int(nonzero.sum())
        stats.n_sign_agree += int((nonzero & (np.sign(dm) == np.sign(elected))).sum())

    stats.per_piece.append(
        {
            "tensor": label,
            "layer": layer,
            "n": n,
            "scales": [scales[i] for i in range(k)],
            "normalised": normalised,
        }
    )


def slope_step(num: np.ndarray, den: np.ndarray) -> dict[str, Any] | None:
    """Best two-level step of the slope curve of one parent. ``kept_fraction`` is the
    share of elements (by magnitude rank) on the high level."""
    ok = den > 0
    if int(ok.sum()) < len(den):
        return None
    s = num / den
    nb = len(s)
    # a bin's slope has variance proportional to 1 / den: weight by den
    w = den / den.sum()

    def level(lo: int, hi: int) -> tuple[float, float]:
        ww = w[lo:hi]
        mean = float((ww * s[lo:hi]).sum() / ww.sum())
        return mean, float((ww * (s[lo:hi] - mean) ** 2).sum())

    best: tuple[float, int] | None = None
    for m in range(1, nb):
        sse = level(0, m)[1] + level(m, nb)[1]
        if best is None or sse < best[0]:
            best = (sse, m)
    assert best is not None
    m = best[1]
    return {
        "low": level(0, m)[0],
        "high": level(m, nb)[0],
        "kept_fraction": (nb - m) / nb,
        "flat_sse": level(0, nb)[1],
        "step_sse": best[0],
        "curve": [float(x) for x in s],
    }


def scaling_correlation(scaling: np.ndarray) -> float | None:
    """Correlation between squared residual and squared scaled parent deltas."""
    n, sr, sv, srv, srr, svv = (float(x) for x in scaling)
    if n <= 1:
        return None
    var_r = srr / n - (sr / n) ** 2
    var_v = svv / n - (sv / n) ** 2
    if var_r <= 0 or var_v <= 0:
        return None
    return (srv / n - sr * sv / n**2) / float(np.sqrt(var_r * var_v))


def spectrum_summary(resid: np.ndarray, noise_energy: float) -> dict[str, float | list[float]]:
    """Largest singular values of a residual matrix by fixed-seed subspace iteration,
    with the stable rank and the largest singular value pure noise would give."""
    rows, cols = resid.shape
    top = min(SPECTRUM_TOP, rows, cols)
    rng = np.random.default_rng(SPECTRUM_SEED)
    qm, _ = np.linalg.qr(rng.standard_normal((cols, top)))
    for _ in range(SPECTRUM_ITERATIONS):
        qm, _ = np.linalg.qr(resid.T @ (resid @ qm))
    sigma = np.linalg.svd(resid @ qm, compute_uv=False)
    fro2 = float(np.sum(resid * resid))
    s0 = float(sigma[0]) if sigma.size else 0.0
    noise_sd = float(np.sqrt(max(noise_energy, 0.0) / (rows * cols)))
    return {
        "sigma_top": [float(x) for x in sigma],
        "stable_rank": fro2 / (s0 * s0) if s0 > 0 else 0.0,
        "top_energy_fraction": float(np.sum(sigma * sigma)) / fro2 if fro2 > 0 else 0.0,
        "noise_sigma_edge": noise_sd * float(np.sqrt(rows) + np.sqrt(cols)),
    }

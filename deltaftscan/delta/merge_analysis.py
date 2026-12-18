"""Measurement part of the merge check: one streaming pass, fits, method signatures.

``analyse`` reads every comparable tensor once and returns an ``Analysis``: Gram
matrices per tensor, global / per-layer / per-role fits, the SLERP, masked-merge and
layer-map statistics. ``decide_method`` names the best-matching method and
``residual_section`` describes what the parents leave unexplained. Nothing here knows
about declarations; ``deltaftscan.delta.merge`` compares these measurements with them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deltaftscan.delta import merge_constants as C
from deltaftscan.delta.merge_elementwise import (
    ElementStats,
    analyse_piece,
    scaling_correlation,
    slope_step,
    spectrum_summary,
)
from deltaftscan.delta.merge_fit import Fit, at_noise, delta_basis, gram, solve, weight_basis, weights_from_fit
from deltaftscan.delta.merge_layers import SketchStore, layer_count, layer_map
from deltaftscan.delta.merge_stream import Piece, Plan, iter_pieces, load_piece, make_plan, pieces_of, sketch
from deltaftscan.io import quant
from deltaftscan.io.source import TensorSource

MERGED_LABEL = "<merged>"
BASE_LABEL = "<base>"

MASKED_METHODS = ("ties", "dare", "dare_ties", "dare_linear")

READINGS = {
    "linear": "one linear combination of the parents, the same in every tensor, with weights summing to 1",
    "task_arithmetic": "one linear combination of the parents' deltas, the same in every tensor, "
    "with weights that do not sum to 1",
    "linear_per_layer": "a linear combination of the parents whose weights change between tensors "
    "(per-layer or per-module weights)",
    "linear_weights": "a linear combination of the full parent weights that is not a combination of "
    "their deltas alone (weights of the full models do not sum to 1)",
    "slerp": "spherical interpolation between the two parents, tensor by tensor",
    "ties": "magnitude-trimmed parent deltas combined with a per-element sign election (TIES)",
    "dare_ties": "randomly dropped and rescaled parent deltas combined with a per-element sign election (DARE-TIES)",
    "dare_linear": "randomly dropped and rescaled parent deltas added up (DARE-linear)",
    "dare": "randomly dropped parent deltas (DARE); the way they are combined was not determined",
    "passthrough": "blocks copied unchanged from the parents (passthrough / slices)",
    "unidentified": "no tested merge method reproduces the merged weights from these parents",
}


@dataclass
class ParentSpec:
    """One candidate parent. ``declared`` is False for a file the caller wants tested
    although the card does not name it. ``weight`` and ``density`` are the declared
    values (a number, a per-layer list as in mergekit, or None)."""

    name: str
    source: TensorSource
    declared: bool = True
    weight: Any = None
    density: Any = None


def pct(x: float) -> str:
    """A fraction as a percentage that stays readable when very small."""
    if x == 0:
        return "0%"
    return f"{x:.3%}" if abs(x) >= 1e-5 else f"{x * 100:.2g}%"


# ------------------------------------------------------------------------- one pass


@dataclass
class _Rec:
    label: str
    name: str
    role: str
    layer: int | None
    shape: tuple[int, ...]
    chunked: bool
    n: int
    q: np.ndarray
    gw: np.ndarray
    gd: np.ndarray | None
    fit_w: Fit
    fit_d: Fit | None = None
    fit_x: Fit | None = None
    spectrum: dict[str, Any] | None = None
    quantized: bool = False


@dataclass
class _Pass:
    k: int
    has_base: bool
    a_d: np.ndarray
    a_w: np.ndarray
    recs: list[_Rec]
    elem: ElementStats
    store: SketchStore
    any_quantized: bool
    #: pieces whose merged delta is too small for the storage precision; not fitted
    unresolved: list[dict[str, Any]] = field(default_factory=list)


def _run_pass(
    merged: TensorSource,
    base: TensorSource | None,
    parents: Sequence[ParentSpec],
    pieces: Sequence[Piece],
    labels: dict[str, str],
) -> _Pass:
    k = len(parents)
    a_d, a_w = delta_basis(k), weight_basis(k)
    out = _Pass(k, base is not None, a_d, a_w, [], ElementStats(k), SketchStore(), False)
    for piece in pieces:
        lm = load_piece(merged, piece, is_input=False)
        lps = [load_piece(p.source, piece, is_input=True) for p in parents]
        lb = load_piece(base, piece, is_input=True) if base is not None else None
        out.store.add(labels["merged"], piece.name, *sketch(lm))
        for p, lp in zip(parents, lps, strict=True):
            out.store.add(p.name, piece.name, *sketch(lp))
        if lb is not None:
            out.store.add(labels["base"], piece.name, *sketch(lb))
        loaded = [x for x in [lb, *lps, lm] if x is not None]
        quantized = any(x.quantized for x in loaded)
        out.any_quantized |= quantized
        q = np.array([lb.noise_energy if lb is not None else 0.0, *[x.noise_energy for x in lps], lm.noise_energy])
        n = lm.values.size
        wm, wps = lm.values, [x.values for x in lps]
        # When the merged delta is of the order of the storage step, rounding is no
        # longer independent of the signal and a fit would be biased: leave it out.
        reference = lb.values if lb is not None else wps[0]
        target_energy = float(np.sum((wm - reference) ** 2))
        target_noise = float(q[k + 1] + (q[0] if lb is not None else q[1]))
        if target_energy < C.RESOLUTION_SNR_MIN * target_noise:
            out.unresolved.append({"tensor": piece.label, "elements": n})
            continue
        gw = gram([wps[0], *[w - wps[0] for w in wps[1:]], wm - wps[0]])
        rec = _Rec(
            label=piece.label,
            name=piece.name,
            role=piece.info.role.value,
            layer=piece.info.layer,
            shape=tuple(wm.shape),
            chunked=piece.rows is not None,
            n=n,
            q=q,
            gw=gw,
            gd=None,
            fit_w=solve(gw, a_w, q, n, range(k), k),
            quantized=quantized,
        )
        if lb is not None:
            wb = lb.values
            dm = wm - wb
            dps = [w - wb for w in wps]
            rec.gd = gram([*dps, wb, dm])
            rec.fit_d = solve(rec.gd, a_d, q, n, range(k), k + 1)
            rec.fit_x = solve(rec.gd, a_d, q, n, range(k + 1), k + 1)
            if not rec.fit_x.is_at_noise:
                resid = dm - rec.fit_x.coef[k] * wb
                for i in range(k):
                    resid -= rec.fit_x.coef[i] * dps[i]
                if resid.ndim == 2:
                    rec.spectrum = spectrum_summary(resid, rec.fit_x.noise)
                if n >= C.MIN_ELEMENTWISE_N and not rec.fit_w.is_at_noise:
                    tol = None
                    if not quantized:
                        unit = loaded[0].unit()
                        for x in loaded[1:]:
                            unit = np.maximum(unit, x.unit())
                        tol = C.EXACT_ULPS * unit
                    resid_d = dm.copy()
                    for i in range(k):
                        resid_d -= rec.fit_d.coef[i] * dps[i]
                    analyse_piece(
                        out.elem,
                        label=piece.label,
                        layer=piece.info.layer,
                        dm=dm,
                        dps=dps,
                        tol=tol,
                        resid=resid_d,
                        alpha=rec.fit_d.coef,
                    )
        elif not rec.fit_w.is_at_noise and wm.ndim == 2:
            w, _, _ = weights_from_fit(rec.fit_w)
            resid = wm.copy()
            for i in range(k):
                resid -= w[i] * wps[i]
            rec.spectrum = spectrum_summary(resid, rec.fit_w.noise)
        out.recs.append(rec)
    return out


def _complete_sketches(
    store: SketchStore, label: str, source: TensorSource, chunk_elements: int, *, is_input: bool
) -> None:
    """Sketch the block tensors of ``source`` the main pass did not read (same row
    chunks as the main pass, so sketches of equal shapes sample equal positions)."""
    for info in source.tensors():
        if info.layer is None or store.has(label, info.name) or not quant.can_load(info.stored_dtype):
            continue
        for piece in pieces_of(info, chunk_elements):
            store.add(label, info.name, *sketch(load_piece(source, piece, is_input=is_input)))


# --------------------------------------------------------------------- aggregation


def _sum_fit(recs: Sequence[_Rec], which: str, a: np.ndarray, regs: Sequence[int], target: int) -> Fit | None:
    grams = [getattr(r, which) for r in recs]
    if not grams or grams[0] is None:
        return None
    g = np.sum(grams, axis=0)
    q = np.sum([r.q for r in recs], axis=0)
    return solve(g, a, q, sum(r.n for r in recs), regs, target)


def _local_totals(recs: Sequence[_Rec], which: str) -> tuple[float, float, float]:
    """(residual, noise, target energy) summed over the per-tensor fits."""
    fits = [getattr(r, which) for r in recs]
    return (sum(f.rss for f in fits), sum(f.noise for f in fits), sum(f.yy for f in fits))


def _spread(recs: Sequence[_Rec], k: int, center: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for i in range(k):
        num = den = 0.0
        for r in recs:
            f = r.fit_d
            if f is None or not (f.active[i] and f.identifiable[i]):
                continue
            w = float(r.gd[i, i])
            num += w * (f.coef[i] - center[i]) ** 2
            den += w
        out.append(math.sqrt(num / den) if den > 0 else None)
    return out


def _fit_json(fit: Fit, names: Sequence[str], coef: np.ndarray, cov: np.ndarray, ident: np.ndarray) -> dict[str, Any]:
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    identifiable = bool(np.all(ident[fit.active])) and bool(np.any(fit.active))
    ones = np.ones(len(coef))
    return {
        "identifiable": identifiable,
        "condition_number": fit.cond,
        "coefficients": [
            {
                "parent": names[i],
                "value": float(coef[i]) if ident[i] else None,
                "stderr": float(se[i]) if ident[i] else None,
                "identifiable": bool(ident[i]),
                "has_signal": bool(fit.active[i]),
            }
            for i in range(len(names))
        ],
        "sum": float(coef.sum()),
        "sum_stderr": float(math.sqrt(max(float(ones @ cov @ ones), 0.0))),
        "r2": fit.r2,
        "residual_energy": fit.rss,
        "residual_norm": math.sqrt(max(fit.rss, 0.0)),
        "noise_energy": fit.noise,
        "target_energy": fit.yy,
        "unexplained_fraction": fit.unexplained_fraction,
        "noise_fraction": fit.noise / fit.yy if fit.yy > 0 else 0.0,
        "at_noise": fit.is_at_noise,
        "elements": fit.n,
    }


def _group_rows(
    ps: _Pass, key: str, global_fit: Fit, names: Sequence[str], use_delta: bool
) -> list[dict[str, Any]]:
    groups: dict[Any, list[_Rec]] = {}
    for r in ps.recs:
        g = getattr(r, key)
        if g is not None:
            groups.setdefault(g, []).append(r)
    rows = []
    k = ps.k
    for g in sorted(groups):
        recs = groups[g]
        if use_delta:
            fit = _sum_fit(recs, "gd", ps.a_d, range(k), k + 1)
            coef, ident = fit.coef, fit.identifiable
            se = fit.stderr
            a, which = ps.a_d, "gd"
        else:
            fit = _sum_fit(recs, "gw", ps.a_w, range(k), k)
            coef, cov, ident = weights_from_fit(fit)
            se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            a, which = ps.a_w, "gw"
        gsum = np.sum([getattr(r, which) for r in recs], axis=0)
        qsum = np.sum([r.q for r in recs], axis=0)
        rss_g, noise_g = global_fit.residual_on(gsum, a, qsum)
        local = "fit_d" if use_delta else "fit_w"
        rss_l, noise_l, yy = _local_totals(recs, local)
        rows.append(
            {
                key: g,
                "coefficients": [float(coef[i]) if ident[i] else None for i in range(k)],
                "stderr": [float(se[i]) if ident[i] else None for i in range(k)],
                "sum": float(coef.sum()),
                "delta_energy": yy,
                "unexplained_fraction_group_fit": fit.unexplained_fraction,
                "unexplained_fraction_global_fit": max(rss_g - noise_g, 0.0) / yy if yy > 0 else 0.0,
                "unexplained_fraction_tensor_fit": max(rss_l - noise_l, 0.0) / yy if yy > 0 else 0.0,
                "at_noise_global_fit": at_noise(rss_g, noise_g, yy),
            }
        )
    return rows


# -------------------------------------------------------------------------- SLERP


def _slerp_piece(rec: _Rec) -> dict[str, float] | None:
    """Angle between the two parents and the interpolation parameter of one tensor."""
    g = rec.gw
    g11, g1d, gdd = float(g[0, 0]), float(g[0, 1]), float(g[1, 1])
    n2 = g11 + 2.0 * g1d + gdd
    if g11 <= 0 or n2 <= 0:
        return None
    sin_o = math.sqrt(max(g11 * gdd - g1d * g1d, 0.0) / (g11 * n2))
    cos_o = (g11 + g1d) / math.sqrt(g11 * n2)
    omega = math.atan2(sin_o, cos_o)
    w, cov, _ = weights_from_fit(rec.fit_w)
    a, b = float(w[0]), float(w[1])
    t_lin = b / (a + b) if a + b != 0 else 0.0
    if omega > 1e-9:
        t_b = math.asin(min(max(b * sin_o, -1.0), 1.0)) / omega
        t_a = 1.0 - math.asin(min(max(a * sin_o, -1.0), 1.0)) / omega
        t = 0.5 * (t_a + t_b)
        predicted = (math.sin((1.0 - t) * omega) + math.sin(t * omega)) / sin_o - 1.0
    else:
        t_a = t_b = t = t_lin
        predicted = 0.0
    return {
        "omega": omega,
        "cos": cos_o,
        "a": a,
        "b": b,
        "t": t,
        "t_a": t_a,
        "t_b": t_b,
        "t_linear": t_lin,
        "excess": a + b - 1.0,
        "excess_predicted": predicted,
        "excess_stderr": float(rec.fit_w.stderr[0]),
    }


def _slerp_signature(ps: _Pass) -> dict[str, Any]:
    if ps.k != 2:
        return {"applicable": False, "consistent": False, "reading": "SLERP is defined for two parents."}
    num = den = t_num = t_den = 0.0
    used = 0
    per_layer: dict[int, list[float]] = {}
    rows = []
    for rec in ps.recs:
        if not rec.fit_w.is_at_noise or not bool(np.all(rec.fit_w.identifiable)):
            continue
        s = _slerp_piece(rec)
        if s is None:
            continue
        t_num += rec.n * s["t"]
        t_den += rec.n
        if rec.layer is not None:
            acc = per_layer.setdefault(int(rec.layer), [0.0, 0.0])
            acc[0] += rec.n * s["t"]
            acc[1] += rec.n
        rows.append({"tensor": rec.label, "t": s["t"], "angle": s["omega"], "norm_excess": s["excess"]})
        resolvable = (
            not rec.chunked
            and s["cos"] <= C.SLERP_DOT_THRESHOLD
            and s["excess_predicted"] > C.SIGMA * s["excess_stderr"]
            and s["excess_predicted"] > 0
        )
        if resolvable:
            used += 1
            num += rec.n * s["excess"] * s["excess_predicted"]
            den += rec.n * s["excess_predicted"] ** 2
    score = num / den if den > 0 else None
    consistent = score is not None and C.SLERP_SCORE_MIN <= score <= C.SLERP_SCORE_MAX
    if score is None:
        reading = (
            "No tensor resolves the difference between spherical and linear interpolation "
            "(parents too close, or storage too coarse)."
        )
    elif consistent:
        reading = (
            f"The merged tensors are longer than a linear interpolation by the amount SLERP predicts "
            f"(score {score:.3f}, 1 = SLERP, 0 = linear)."
        )
    else:
        reading = f"Norm behaviour does not match SLERP (score {score:.3f}, 1 = SLERP, 0 = linear)."
    return {
        "applicable": True,
        "consistent": consistent,
        "score": score,
        "tensors_resolved": used,
        "t": t_num / t_den if t_den > 0 else None,
        "t_per_layer": [{"layer": layer, "t": v[0] / v[1]} for layer, v in sorted(per_layer.items())],
        "tensors": rows[: C.TOP_TENSORS],
        "reading": reading,
    }


# ------------------------------------------------------------------ masked merges


def _masked_signature(ps: _Pass, names: Sequence[str], alpha: np.ndarray, excess: float, gdiag: np.ndarray) -> dict[str, Any]:
    """TIES / DARE statistics from the element counters."""
    e = ps.elem
    k = ps.k
    out: dict[str, Any] = {"elements_analysed": int(e.n), "elements_exact": int(e.n_exact), "method": None}
    steps = [slope_step(e.slope_num[i], e.slope_den[i]) for i in range(k)]
    out["slope_curve"] = [
        None
        if s is None
        else {"parent": names[i], "low": s["low"], "high": s["high"], "kept_fraction": s["kept_fraction"], "curve": s["curve"]}
        for i, s in enumerate(steps)
    ]
    corr = scaling_correlation(e.scaling)
    out["residual_scaling_correlation"] = corr
    if e.n == 0:
        out["reading"] = "No tensor needed element-wise analysis."
        return out

    if e.n_exact > 0:
        n = float(e.n_exact)
        found = [i for i in range(k) if e.found_n[i] > 0.5 * e.n_exact]
        scale = [float(e.scale_sum[i] / e.found_n[i]) if e.found_n[i] else None for i in range(k)]
        scale_sd = [
            math.sqrt(max(float(e.scale_sq[i] / e.found_n[i]) - scale[i] ** 2, 0.0)) if e.found_n[i] else None
            for i in range(k)
        ]
        multi = e.n_multi_uniform + e.n_multi_mixed
        out.update(
            {
                "zero_fraction": e.n_zero / n,
                "single_parent_fraction": [e.n_single[i] / n for i in range(k)],
                "single_parent_ratio": scale,
                "single_parent_ratio_spread": scale_sd,
                "multi_parent_fraction": multi / n,
                "mixed_sign_share": e.n_multi_mixed / multi if multi else None,
                "elements_reproduced": 1.0 - e.n_unexplained / n,
                "unexplained_energy_fraction": e.energy_unexplained / e.energy if e.energy > 0 else 0.0,
                "elected_sign_agreement": e.n_sign_agree / e.n_sign if e.n_sign else None,
                "box_fill": e.n_box_zero / e.n_box if e.n_box else None,
                "normalised_share": e.normalised_n / n,
                "parents_with_pattern": [names[i] for i in found],
            }
        )
        if not found:
            out["reading"] = "No parent's delta appears as an exact per-element multiple in the merged delta."
            return out
        zero_fraction = e.n_zero / n
        reproduced = 1.0 - e.n_unexplained / n
        mixed_share = e.n_multi_mixed / multi if multi else 0.0
        box_fill = out["box_fill"]
        density: list[float | None] = [None] * k
        weights: list[float | None] = [None] * k
        normalised = e.normalised_n > 0.5 * e.n_exact
        method = None
        if zero_fraction >= C.ZERO_FRACTION_MIN and box_fill is not None and box_fill >= C.BOX_FILL_TIES:
            method = "ties"
            for i in found:
                density[i] = e.n_above[i] / e.n_boxed if e.n_boxed else None
        elif zero_fraction >= C.ZERO_FRACTION_MIN:
            for i in found:
                den = e.n_same_zero + e.n_same_single[i]
                density[i] = e.n_same_single[i] / den if den else None
            if multi == 0:
                method = "dare"
            else:
                method = "dare_linear" if mixed_share >= C.MIXED_SIGN_MIN else "dare_ties"
        elif mixed_share < C.MIXED_SIGN_MIN and sum(e.n_single[i] for i in found) > 0:
            method = "ties"
            for i in found:
                density[i] = 1.0
        for i in found:
            if normalised:
                weights[i] = float(e.rel_weight_sum[i] / e.normalised_n)
            elif method == "ties":
                weights[i] = scale[i]
            elif method in ("dare", "dare_ties", "dare_linear") and density[i] is not None:
                weights[i] = scale[i] * density[i]
        if method is not None and reproduced < C.SUBSET_EXPLAINED_MIN:
            out["partial"] = True
        out.update(
            {
                "method": method,
                "density": density,
                "weights": weights,
                "weights_normalised": normalised,
                "weight_per_tensor": e.per_piece[: 4 * C.TOP_TENSORS],
            }
        )
        if method == "ties":
            out["reading"] = (
                f"{zero_fraction:.1%} of the elements are exactly unchanged from the base, and these are exactly "
                f"the elements where every parent's delta is below a per-parent magnitude threshold "
                f"(box fill {box_fill if box_fill is not None else 1.0:.3f}); sums over several parents never "
                f"have mixed signs. {reproduced:.1%} of the elements are reproduced."
            )
        elif method is not None:
            out["reading"] = (
                f"{zero_fraction:.1%} of the elements are exactly unchanged from the base, independent of the "
                f"parents' magnitudes (box fill {box_fill if box_fill is not None else 0.0:.3f}); surviving elements are scaled "
                f"copies of the parents' deltas. {reproduced:.1%} of the elements are reproduced."
            )
        else:
            out["reading"] = "Element patterns were found but match neither magnitude trimming nor random dropping."
        return out

    # quantized files: noise-robust statistics only
    out["exact_patterns"] = "not available: at least one file is quantized or stored too coarsely"
    trimmed = [
        s is not None and s["high"] > 0 and s["low"] < C.SLOPE_STEP_RATIO * s["high"] and s["kept_fraction"] <= 1.0 - 2.0 / C.SLOPE_BINS
        for s in steps
    ]
    density = [None] * k
    if any(trimmed):
        for i in range(k):
            if trimmed[i]:
                density[i] = steps[i]["kept_fraction"]
        out.update({"method": "ties", "density": density, "weights": [None] * k})
        out["reading"] = (
            "The smallest-magnitude part of a parent's delta does not contribute to the merged delta "
            "(a step in the slope curve), as magnitude trimming produces. Estimated from noisy data."
        )
    elif corr is not None and corr >= C.RESIDUAL_SCALING_CORR_MIN:
        signal = float(np.sum(alpha**2 * gdiag))
        common = signal / (signal + excess) if signal + excess > 0 else None
        out.update({"method": "dare", "density": [common] * k, "weights": [float(a) for a in alpha]})
        out["density_assumption"] = "one common density, from the residual energy"
        out["reading"] = (
            f"The squared residual of the linear fit grows with the parents' squared deltas (correlation {corr:.2f}), "
            "as random dropping with rescaling produces. Estimated from noisy data; one common density is assumed."
        )
    else:
        out["reading"] = "No trimming step and no residual scaling with the parents' deltas."
    return out


# ------------------------------------------------------------------------ analysis


@dataclass
class Analysis:
    """Everything measured, before any comparison with declarations."""

    ps: _Pass
    names: list[str]
    plan: Plan
    counts: dict[str, int]  # blocks per model
    structure_differs: bool
    lmap: dict[str, Any]
    fit_w: Fit | None = None  # global full-weight fit; None when nothing was comparable
    fit_d: Fit | None = None  # global task-vector fit; None without a base
    w_coef: np.ndarray | None = None
    w_cov: np.ndarray | None = None
    w_ident: np.ndarray | None = None
    spread: list[float | None] | None = None
    #: (residual, noise) summed over per-tensor fits: "delta", "extended", "weights"
    local: dict[str, tuple[float, float]] | None = None
    yy_main: float = 0.0  # merged delta energy (difference from the first parent without a base)
    gdiag: np.ndarray | None = None  # energy of each parent's delta
    fit_json: dict[str, Any] | None = None
    signatures: dict[str, Any] | None = None

    @property
    def k(self) -> int:
        return len(self.names)

    @property
    def has_base(self) -> bool:
        return self.ps.has_base

    @property
    def w_se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.w_cov), 0.0, None))

    @property
    def main_fit(self) -> Fit:
        return self.fit_d if self.fit_d is not None else self.fit_w

    @property
    def main_coef(self) -> np.ndarray:
        return self.fit_d.coef if self.fit_d is not None else self.w_coef

    @property
    def main_se(self) -> np.ndarray:
        return self.fit_d.stderr if self.fit_d is not None else self.w_se

    @property
    def main_ident(self) -> np.ndarray:
        return self.fit_d.identifiable if self.fit_d is not None else self.w_ident

    def local_at_noise(self, which: str) -> bool:
        rss, noise = self.local[which]
        return at_noise(rss, noise, self.yy_main)


def analyse(
    merged: TensorSource,
    base: TensorSource | None,
    specs: Sequence[ParentSpec],
    chunk_elements: int = C.CHUNK_ELEMENTS,
) -> Analysis:
    names = [s.name for s in specs]
    k = len(specs)
    labels = {"merged": MERGED_LABEL, "base": BASE_LABEL}
    others = ([("the base", base)] if base is not None else []) + [(s.name, s.source) for s in specs]
    plan = make_plan(merged, others)
    ps = _run_pass(merged, base, specs, list(iter_pieces(plan, chunk_elements)), labels)

    counts = {"merged": layer_count(merged), **{s.name: layer_count(s.source) for s in specs}}
    if base is not None:
        counts["base"] = layer_count(base)
    reference = counts["base"] if base is not None else counts[names[0]]
    structure_differs = any(c != reference for c in counts.values())
    candidates = [(s.name, s.source) for s in specs] + ([(BASE_LABEL, base)] if base is not None else [])
    _complete_sketches(ps.store, MERGED_LABEL, merged, chunk_elements, is_input=False)
    for label, src in candidates:
        _complete_sketches(ps.store, label, src, chunk_elements, is_input=True)
    lmap = layer_map(ps.store, MERGED_LABEL, merged, candidates)
    an = Analysis(ps, names, plan, counts, structure_differs, lmap)
    if not ps.recs:
        return an

    an.fit_w = _sum_fit(ps.recs, "gw", ps.a_w, range(k), k)
    an.w_coef, an.w_cov, an.w_ident = weights_from_fit(an.fit_w)
    rss_w, noise_w, yy_w = _local_totals(ps.recs, "fit_w")
    an.local = {"weights": (rss_w, noise_w)}
    an.fit_json = {"task_vector": None, "full_weights": _fit_json(an.fit_w, names, an.w_coef, an.w_cov, an.w_ident)}
    if base is not None:
        an.fit_d = _sum_fit(ps.recs, "gd", ps.a_d, range(k), k + 1)
        an.fit_json["task_vector"] = _fit_json(an.fit_d, names, an.fit_d.coef, an.fit_d.cov, an.fit_d.identifiable)
        an.spread = _spread(ps.recs, k, an.fit_d.coef)
        for i in range(k):
            an.fit_json["task_vector"]["coefficients"][i]["spread"] = an.spread[i]
        rss_d, noise_d, an.yy_main = _local_totals(ps.recs, "fit_d")
        rss_x, noise_x, _ = _local_totals(ps.recs, "fit_x")
        an.local["delta"] = (rss_d, noise_d)
        an.local["extended"] = (rss_x, noise_x)
        an.gdiag = np.array([sum(float(r.gd[i, i]) for r in ps.recs) for i in range(k)])
    else:
        an.spread = [None] * k
        an.yy_main = yy_w
        an.gdiag = np.zeros(k)
    an.fit_json["per_layer"] = _group_rows(ps, "layer", an.main_fit, names, an.has_base)
    an.fit_json["per_role"] = _group_rows(ps, "role", an.main_fit, names, an.has_base)
    an.signatures = _signatures(an)
    return an


def _signatures(an: Analysis) -> dict[str, Any]:
    k, fit = an.k, an.main_fit
    out: dict[str, Any] = {"passthrough": an.lmap}
    global_ok = fit.is_at_noise
    out["linear"] = {
        "consistent": global_ok,
        "unexplained_fraction": fit.unexplained_fraction,
        "noise_fraction": fit.noise / fit.yy if fit.yy > 0 else 0.0,
        "coefficient_sum": float(an.main_coef.sum()),
        "reading": (
            "One set of coefficients reproduces every tensor to within storage noise."
            if global_ok
            else f"One set of coefficients leaves {pct(fit.unexplained_fraction)} of the energy unexplained."
        ),
    }
    ranges: list[float] = []
    roughness: list[float | None] = []
    for i in range(k):
        vals = [row["coefficients"][i] for row in an.fit_json["per_layer"] if row["coefficients"][i] is not None]
        ranges.append(max(vals) - min(vals) if vals else 0.0)
        if len(vals) >= 4 and np.var(vals) > 0:
            # mean squared step over twice the variance: 1 for unordered values, small for a smooth curve
            roughness.append(float(np.mean(np.diff(vals) ** 2) / (2.0 * np.var(vals))))
        else:
            roughness.append(None)
    local_ok = an.local_at_noise("delta" if an.has_base else "weights")
    out["per_layer"] = {
        "consistent": local_ok and not global_ok,
        "tensor_fits_at_noise": local_ok,
        "coefficient_range": ranges,
        "roughness": roughness,
        "varies": max(ranges) > C.LAYER_VARIATION_MIN,
        "reading": (
            "Coefficients fitted per tensor reproduce the merged weights; they differ between layers "
            f"by up to {max(ranges):.3f}. Roughness below 0.5 means a smooth curve over depth."
            if local_ok and not global_ok
            else "Per-layer coefficients are listed under fit.per_layer."
        ),
    }
    out["slerp"] = _slerp_signature(an.ps)
    if an.has_base:
        rss_d, noise_d = an.local["delta"]
        out["masked"] = _masked_signature(an.ps, an.names, an.main_coef, max(rss_d - noise_d, 0.0), an.gdiag)
    else:
        out["masked"] = {"method": None, "reading": "Not tested: TIES and DARE need the base."}
    return out


def decide_method(an: Analysis) -> tuple[str, str]:
    """(best-matching method, plain-language reading). Order matters: a more
    specific signature is tested before the more general one that contains it."""
    sig = an.signatures
    lmap, slerp, masked = sig["passthrough"], sig["slerp"], sig["masked"]
    has_base = an.has_base
    alpha_sum = float(an.main_coef.sum())
    global_ok = an.main_fit.is_at_noise
    local_ok = an.local_at_noise("delta" if has_base else "weights")
    weights_ok = an.local_at_noise("weights")
    extended_ok = has_base and an.local_at_noise("extended")
    passthrough = lmap["complete"] and (len(lmap["sources_used"]) >= 2 or lmap["shifted"] or an.structure_differs)
    if passthrough:
        best = "passthrough"
    elif weights_ok and slerp.get("consistent"):
        # before the linear fits: the norm excess of SLERP is measured on coefficients
        # and can be significant while its energy is below the storage noise
        best = "slerp"
    elif global_ok:
        best = "linear" if (not has_base or abs(alpha_sum - 1.0) <= C.ALPHA_SUM_TOL) else "task_arithmetic"
    elif local_ok:
        best = "linear_per_layer"
    elif weights_ok or extended_ok:
        best = "linear_weights"
    elif masked.get("method"):
        best = masked["method"]
    else:
        best = "unidentified"
    reading = READINGS[best]
    if best in ("linear", "task_arithmetic", "linear_per_layer") and slerp.get("applicable") and slerp.get("score") is None:
        reading += "; spherical and linear interpolation cannot be told apart for these files"
    if not has_base:
        reading += " (no base given: TIES and DARE were not tested)"
    return best, reading


def _excess(r: _Rec) -> float:
    """Residual energy above noise of the best linear fit of one tensor."""
    fits = [f for f in (r.fit_d, r.fit_x, r.fit_w) if f is not None]
    return min(max(f.rss - f.noise, 0.0) for f in fits)


def _shares(recs: Sequence[_Rec], key: str, total: float) -> list[dict[str, Any]]:
    acc: dict[Any, float] = {}
    for r in recs:
        g = getattr(r, key)
        acc[g] = acc.get(g, 0.0) + _excess(r)
    rows = [{key: g, "share_of_unexplained": v / total if total > 0 else 0.0} for g, v in acc.items()]
    return sorted(rows, key=lambda row: (-row["share_of_unexplained"], str(row[key])))


def residual_section(an: Analysis, best: str) -> dict[str, Any]:
    """What the parents do not explain, where it sits, and what could have been seen."""
    recs = an.ps.recs
    yy = an.yy_main
    what = "merged delta" if an.has_base else "difference between the merged model and the first parent"
    best_rss, best_noise = min(an.local.values(), key=lambda t: t[0] - t[1])
    linear_unexplained = max(best_rss - best_noise, 0.0) / yy if yy > 0 else 0.0
    noise_fraction = best_noise / yy if yy > 0 else 0.0
    limit_fraction = (C.NOISE_FACTOR - 1.0) * noise_fraction + C.RESIDUAL_FLOOR
    mean_parent = None
    if an.has_base:
        act = [float(g) for g, a in zip(an.gdiag, an.fit_d.active, strict=True) if a]
        mean_parent = sum(act) / len(act) if act else None

    def as_weight(fraction: float) -> float | None:
        if mean_parent is None or mean_parent <= 0 or yy <= 0:
            return None
        return math.sqrt(fraction * yy / mean_parent)

    total = sum(_excess(r) for r in recs)
    ranked = [r for r in sorted(recs, key=lambda r: (-_excess(r), r.label)) if _excess(r) > 0][: C.TOP_TENSORS]
    top = []
    for r in ranked:
        energy = (r.fit_d or r.fit_w).yy
        top.append(
            {
                "tensor": r.label,
                "layer": r.layer,
                "role": r.role,
                "unexplained_fraction_of_tensor": _excess(r) / energy if energy > 0 else 0.0,
                "share_of_unexplained": _excess(r) / total if total > 0 else 0.0,
                "spectrum": r.spectrum,
            }
        )
    ranks = [r.spectrum["stable_rank"] for r in ranked if r.spectrum]
    median_rank = float(np.median(ranks)) if ranks else None
    masked = an.signatures["masked"]
    limit_weight = None
    if best in MASKED_METHODS:
        unexplained = masked.get("unexplained_energy_fraction")
        above = unexplained is not None and unexplained > C.ELEMENT_UNEXPLAINED_MAX
        limit_shown = C.ELEMENT_UNEXPLAINED_MAX
        limit_text = (
            "For a masked merge the residual is counted per element; a share of the delta energy below "
            f"{C.ELEMENT_UNEXPLAINED_MAX:.0%} in non-reproduced elements is not reported."
        )
        if unexplained is None:
            limit_text = "Per-element patterns are not available for quantized files, so no residual was assessed."
    elif best == "passthrough":
        unexplained, above, limit_shown = 0.0, False, None
        limit_text = (
            "Blocks are compared for equality within storage noise; a change inside a copied block "
            "below that noise is not seen."
        )
    else:
        unexplained = linear_unexplained
        above = not at_noise(best_rss, best_noise, yy)
        limit_shown = limit_fraction
        limit_weight = as_weight(limit_fraction)
        limit_text = (
            f"Storage noise is {pct(noise_fraction)} of the energy of the {what}; an unexplained share above "
            f"{pct(limit_fraction)} would have been reported."
        )
        if limit_weight is not None:
            limit_text += (
                " For an undeclared parent whose delta has the average norm of the given parents' deltas and "
                f"is uncorrelated with them, that is a weight of about {limit_weight:.2g}."
            )
    return {
        "unexplained_fraction": unexplained,
        "equivalent_weight": as_weight(unexplained) if unexplained and above and best not in MASKED_METHODS else None,
        "linear_family_unexplained_fraction": linear_unexplained,
        "global_fit_unexplained_fraction": an.main_fit.unexplained_fraction,
        "noise_fraction": noise_fraction,
        "above_noise": above,
        "detection_limit_fraction": limit_shown,
        "detection_limit_weight": limit_weight,
        "detection_limit": limit_text,
        "top_tensors": top,
        "by_layer": _shares(recs, "layer", total)[: 2 * C.TOP_TENSORS],
        "by_role": _shares(recs, "role", total),
        "spectrum": {
            "median_stable_rank": median_rank,
            "reading": (
                None
                if median_rank is None
                else "low stable rank: the unexplained part is concentrated in a few directions"
                if median_rank < C.LOW_STABLE_RANK
                else "high stable rank: the unexplained part is spread over many directions"
            ),
        },
    }

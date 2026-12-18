"""Merge check: test what a card says about a merge against the weights.

Given a merged model ``M``, the parents ``P_1 .. P_k`` it is said to come from and
(usually) their common base ``B``, the check

* fits ``dW_M ~ sum_i alpha_i dW_i`` (``dW_x = W_x - W_B``) globally, per layer, per
  role and per tensor, and ``W_M ~ sum_i w_i W_i`` without the task-vector assumption;
* tests the signatures of the common merge methods (linear / task arithmetic,
  per-layer weights, SLERP, TIES, DARE, passthrough slices);
* reports what the parents do not explain, where it sits, and the smallest
  contribution the fit could have seen at the files' storage precision;
* gives each declared parent, proportion, density and the declared method a result.

The measurements are in ``merge_analysis`` (streamed one tensor or row chunk at a
time; only small Gram matrices and counters are kept). This module compares them with
the declarations. Tolerances are in ``merge_constants``. Results are measurements on
files ("not found in the weights", "undeclared"); nothing here states why a file is
the way it is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.delta import merge_constants as C
from deltaftscan.delta.merge_analysis import (
    MASKED_METHODS,
    READINGS,
    Analysis,
    ParentSpec,
    analyse,
    decide_method,
    pct,
    residual_section,
)
from deltaftscan.io.source import TensorSource
from deltaftscan.report.schema import NOTICE, SCHEMA_VERSION, Confidence, Finding, Severity

__all__ = ["MergeReport", "ParentResult", "ParentSpec", "check_merge"]

STAGE = "delta"

CONFIRMED = "confirmed"
NOT_FOUND = "not found in the weights"
NOT_IDENTIFIABLE = "not identifiable"
INCONCLUSIVE = "inconclusive"

#: declared method -> signatures that agree with it
_COMPATIBLE = {
    "linear": {"linear", "linear_per_layer", "linear_weights"},
    "task_arithmetic": {"linear", "task_arithmetic", "linear_per_layer"},
    "slerp": {"slerp"},
    "ties": {"ties"},
    "dare_ties": {"dare_ties", "dare"},
    "dare_linear": {"dare_linear", "dare"},
    "passthrough": {"passthrough"},
}


@dataclass
class ParentResult:
    name: str
    path: str
    declared: bool
    status: str  # confirmed / not found in the weights / not identifiable / inconclusive
    alpha: float | None = None  # coefficient of the global linear fit
    stderr: float | None = None
    spread: float | None = None  # between-tensor spread of the coefficient
    bound: float | None = None  # largest |coefficient| consistent with the data
    fitted_weight: float | None = None  # method-aware estimate compared with the card
    fitted_basis: str = ""
    declared_weight: Any = None
    #: within tolerance / off by x / not declared / not testable / parent not found
    proportion: str = "not declared"
    proportion_delta: float | None = None
    declared_density: Any = None
    fitted_density: float | None = None
    density: str = "not declared"
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class MergeReport:
    base: str | None
    merged: str
    structure: dict[str, Any]
    fit: dict[str, Any]
    signatures: dict[str, Any]
    method: dict[str, Any]
    residual: dict[str, Any]
    parents: list[ParentResult]
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def flags(self) -> list[Finding]:
        return [f for f in self.findings if f.severity in (Severity.FLAG, Severity.BLOCK)]

    def to_json(self) -> dict[str, Any]:
        return _rounded(
            {
                "schema_version": SCHEMA_VERSION,
                "check": C.METHOD_ID,
                "notice": NOTICE,
                "base": self.base,
                "merged": self.merged,
                "structure": self.structure,
                "fit": self.fit,
                "signatures": self.signatures,
                "method": self.method,
                "residual": self.residual,
                "parents": [p.to_json() for p in self.parents],
                "findings": [f.to_json() for f in self.findings],
                "notes": self.notes,
            }
        )


def _rounded(obj: Any, digits: int = 6) -> Any:
    """JSON-ready copy with floats rounded to ``digits`` significant digits."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return float(f"{x:.{digits}g}") if math.isfinite(x) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_rounded(v, digits) for v in obj]
    return str(obj)


class _Findings(list):
    def add(
        self, fid: str, severity: Severity, title: str, detail: str = "", effect: float | None = None, **evidence: Any
    ) -> None:
        self.append(
            Finding(
                id=fid,
                stage=STAGE,
                severity=severity,
                title=title,
                detail=detail,
                method=C.METHOD_ID,
                confidence=Confidence.WEIGHT_LEVEL,
                effect_size=None if effect is None else float(f"{effect:.6g}"),
                evidence=_rounded(evidence),
            )
        )


# ------------------------------------------------------------------------ structure


def _structure(an: Analysis, findings: _Findings) -> dict[str, Any]:
    skipped = an.plan.skipped
    if an.structure_differs:
        findings.add(
            "merge.structure.layer_count",
            Severity.NOTE,
            "The models do not have the same number of blocks",
            "The structure of the merged model differs from the base or a parent; fits use the tensors "
            "present under the same name in every file, and the layer map compares all blocks.",
            layers=an.counts,
        )
    if skipped:
        findings.add(
            "merge.tensors.skipped",
            Severity.NOTE,
            f"{len(skipped)} tensor(s) of the merged model could not be compared",
            "They are absent from, or shaped differently in, the base or a parent, and take no part in the fits.",
            tensors=skipped[:20],
        )
    unresolved = an.ps.unresolved
    if unresolved:
        findings.add(
            "merge.tensors.below_resolution",
            Severity.NOTE,
            f"{len(unresolved)} tensor(s) differ from the base by less than the files' storage precision resolves",
            "Their merged delta is of the order of the rounding or quantization step, so they take no part in "
            "the fits; a contribution confined to them would not be seen.",
            tensors=[u["tensor"] for u in unresolved[:20]],
            elements=sum(u["elements"] for u in unresolved),
        )
    return {
        "layers": an.counts,
        "layer_counts_differ": an.structure_differs,
        "tensors_fitted": len({r.name for r in an.ps.recs}),
        "tensors_below_resolution": len(unresolved),
        "elements_fitted": sum(r.n for r in an.ps.recs),
        "tensors_skipped": len(skipped),
        "skipped": skipped[:50],
        "quantized_sources": an.ps.any_quantized,
    }


# --------------------------------------------------------------------------- method


_LINEAR_SIGNATURES = {"linear", "task_arithmetic", "linear_per_layer"}


def _reduces_to_linear(norm: str | None, specs: Sequence[ParentSpec]) -> bool:
    """True when the declared method, with the declared densities, is arithmetically a
    linear combination: nothing is dropped at density 1, and with a single parent the
    sign election of TIES keeps every element."""
    if norm not in ("ties", "dare_ties", "dare_linear"):
        return False
    densities = [_number(s.density) for s in specs if s.declared]
    if not densities or any(d is None or abs(d - 1.0) > 1e-9 for d in densities):
        return False
    return norm == "dare_linear" or len(densities) == 1


def _judge_method(
    declared: str | None,
    best: str,
    reading: str,
    an: Analysis,
    findings: _Findings,
    specs: Sequence[ParentSpec] = (),
) -> dict[str, Any]:
    norm = declared.lower().replace("-", "_").replace(" ", "_") if declared else None
    reduced = _reduces_to_linear(norm, specs) and best in _LINEAR_SIGNATURES
    slerp_unresolved = an.signatures["slerp"].get("score") is None
    if norm is None:
        result = "not declared"
    elif norm not in _COMPATIBLE:
        result = "not testable"
    elif best in _COMPATIBLE[norm] or reduced:
        result = "consistent"
    elif norm == "slerp" and best in ("linear", "linear_per_layer") and slerp_unresolved:
        result = "not determined"
    elif best == "unidentified":
        result = "not confirmed"
    else:
        result = "differs"
    detail = f"Best-matching signature: {best} ({READINGS[best]})."
    if reduced:
        detail += (
            f" With the declared density of 1 and the declared parents, '{declared}' drops nothing and is "
            "arithmetically a linear combination, so the two cannot be told apart in the weights."
        )
    evidence = {"declared": declared, "best_match": best, "reduces_to_linear": reduced}
    if result == "differs":
        findings.add(
            "merge.method.differs",
            Severity.FLAG,
            f"Declared merge method '{declared}' does not match the weights",
            detail,
            **evidence,
        )
    elif result == "consistent":
        findings.add(
            "merge.method.consistent",
            Severity.INFO,
            f"Declared merge method '{declared}' is consistent with the weights",
            detail,
            **evidence,
        )
    elif result != "not declared":
        findings.add(
            "merge.method.undetermined",
            Severity.NOTE,
            f"Declared merge method '{declared}' could not be confirmed ({result})",
            detail,
            **evidence,
        )
    return {"declared": declared, "best_match": best, "result": result, "reading": reading}


def _judge_slerp_t(method: dict[str, Any], an: Analysis, declared_t: float, findings: _Findings) -> None:
    """mergekit counts ``t`` from its ``base_model`` (0) to the other model (1); which
    of the two parents that is cannot be seen in the weights, so both are tried."""
    t = float(an.signatures["slerp"]["t"])
    direct, mirrored = t - declared_t, (1.0 - t) - declared_t
    # At the midpoint the two orientations are mathematically tied.
    forward = declared_t == 0.5 or abs(direct) <= abs(mirrored)
    diff = direct if forward else mirrored
    ok = abs(diff) <= C.PROPORTION_TOL
    method["declared_t"] = declared_t
    method["fitted_t"] = t if forward else 1.0 - t
    method["t_counted_from"] = an.names[0] if forward else an.names[1]
    method["t_result"] = "within tolerance" if ok else f"off by {diff:+.3f}"
    findings.add(
        "merge.slerp.t.ok" if ok else "merge.slerp.t.off",
        Severity.INFO if ok else Severity.FLAG,
        f"Declared SLERP parameter t = {declared_t:g}: fitted {method['fitted_t']:.3f} ({method['t_result']})",
        f"t is counted from parent '{method['t_counted_from']}' (0) to the other parent (1); "
        f"tolerance {C.PROPORTION_TOL}.",
        effect=diff,
        declared=declared_t,
        fitted=method["fitted_t"],
    )


def _judge_slices(
    method: dict[str, Any], an: Analysis, declared_slices: Sequence[tuple[str, int, int]], findings: _Findings
) -> None:
    expected: list[tuple[str, int]] = []
    for name, start, end in declared_slices:
        expected += [(name, layer) for layer in range(int(start), int(end))]
    rows = an.lmap["layers"]
    wrong = []
    for row in rows:
        want = expected[row["layer"]] if row["layer"] < len(expected) else None
        got = [(row["source"], row["source_layer"])] + [(a["source"], a["source_layer"]) for a in row["also"]]
        if want is None or want not in got:
            wrong.append({"layer": row["layer"], "declared": want, "found": got[0] if row["source"] else None})
    same = not wrong and len(expected) == len(rows)
    method["slices_result"] = "matches the declared slices" if same else "differs from the declared slices"
    findings.add(
        "merge.slices.match" if same else "merge.slices.differ",
        Severity.INFO if same else Severity.FLAG,
        "The layer map " + method["slices_result"],
        f"Declared: {len(expected)} block(s); merged model: {len(rows)} block(s); {len(wrong)} block(s) differ.",
        effect=float(len(wrong)),
        blocks=wrong[:20],
    )


# ------------------------------------------------------------------------- residual


def _residual_finding(residual: dict[str, Any], an: Analysis, findings: _Findings) -> None:
    unexplained = residual["unexplained_fraction"]
    if not residual["above_noise"]:
        findings.add(
            "merge.residual.at_noise",
            Severity.INFO,
            "No unexplained residual above the detection limit",
            residual["detection_limit"],
            effect=unexplained if unexplained is not None else 0.0,
            noise_fraction=residual["noise_fraction"],
        )
        return
    what = "merged delta" if an.has_base else "difference between the merged model and the first parent"
    top = residual["top_tensors"]
    where = ", ".join(row["tensor"] for row in top[:3])
    equivalent = residual.get("equivalent_weight")
    findings.add(
        "merge.residual.unexplained",
        Severity.FLAG,
        f"{pct(unexplained)} of the {what} is not explained by the given parents",
        "The residual is above storage noise. A parent that was not given, further training after the merge, "
        "or a merge method that was not tested would each produce this."
        + (
            f" As an undeclared parent with a delta of average norm, it would correspond to a weight of about "
            f"{equivalent:.2g}."
            if equivalent is not None
            else ""
        )
        + (f" Largest shares: {where}." if where else "")
        + " "
        + residual["detection_limit"],
        effect=unexplained,
        noise_fraction=residual["noise_fraction"],
        equivalent_weight=equivalent,
        top_tensors=top[:3],
        by_role=residual["by_role"][:4],
        spectrum=residual["spectrum"],
    )


# -------------------------------------------------------------------------- parents


def _linear_status(r: ParentResult, coef: float, se: float, basis: str) -> None:
    r.alpha, r.stderr = coef, se
    r.bound = abs(coef) + C.SIGMA * se
    if abs(coef) - C.SIGMA * se > C.PARENT_PRESENT_MIN:
        r.status = CONFIRMED
        if coef < 0:
            r.note = "negative coefficient"
    elif r.bound < C.PARENT_ABSENT_MAX:
        r.status = NOT_FOUND
    r.fitted_weight, r.fitted_basis = coef, basis


def _passthrough_status(r: ParentResult, an: Analysis) -> None:
    n_layers = sum(1 for row in an.lmap["layers"] if row["source"] == r.name and not row["also"])
    n_other = sum(1 for row in an.lmap["other_tensors"] if row["source"] == r.name and not row["also"])
    r.alpha = r.stderr = r.bound = r.fitted_weight = None
    r.fitted_basis = "passthrough"
    if n_layers or n_other:
        r.status = CONFIRMED
        r.note = f"{n_layers} block(s) and {n_other} other tensor(s) copied from this parent"
    else:
        r.status = NOT_FOUND
        r.note = "no block of the merged model equals a block of this parent"


def _masked_status(r: ParentResult, i: int, best: str, masked: dict[str, Any]) -> float | None:
    """Method-aware weight and density of parent ``i`` in a TIES / DARE merge.
    Returns the uncertainty of the fitted weight, or None to keep the linear one."""
    weight, density = masked["weights"][i], masked["density"][i]
    if r.name not in masked.get("parents_with_pattern", []) and density is None:
        return None
    r.status = CONFIRMED
    r.fitted_weight = None if weight is None else float(weight)
    r.fitted_density = None if density is None else float(density)
    if not masked.get("elements_exact"):
        r.fitted_basis = "task-vector fit (masked merge, noisy files)"
        return None
    if masked.get("weights_normalised"):
        r.fitted_basis = "relative weight from two-parent elements"
    elif best == "ties":
        r.fitted_basis = "single-parent elements"
    else:
        r.fitted_basis = "single-parent elements x density"
    return masked["single_parent_ratio_spread"][i] or 0.0


def _parent_results(an: Analysis, best: str, specs: Sequence[ParentSpec]) -> tuple[list[ParentResult], list[float | None]]:
    """Per-parent result and the uncertainty of each fitted weight."""
    k = an.k
    use_weights = (not an.has_base) or best in ("slerp", "linear_weights")
    coefs, ses, ident = (an.w_coef, an.w_se, an.w_ident) if use_weights else (an.main_coef, an.main_se, an.main_ident)
    active = np.ones(k, dtype=bool) if use_weights else an.main_fit.active
    basis = "full-weight fit" if use_weights else "task-vector fit"
    group = [an.names[i] for i in range(k) if active[i] and not ident[i]]
    masked = an.signatures["masked"]
    results: list[ParentResult] = []
    uncertainties: list[float | None] = []
    for i, s in enumerate(specs):
        r = ParentResult(s.name, str(s.source.path), s.declared, INCONCLUSIVE)
        r.declared_weight, r.declared_density, r.spread = s.weight, s.density, an.spread[i]
        se: float | None = float(ses[i])
        if not active[i]:
            r.status = NOT_IDENTIFIABLE
            r.note = "identical to the base, or different only below storage noise, in every compared tensor"
        elif not ident[i]:
            r.status = NOT_IDENTIFIABLE
            if len(group) > 1:
                combined = float(sum(coefs[j] for j in range(k) if an.names[j] in group))
                others = ", ".join(n for n in group if n != s.name)
                r.note = f"nearly collinear with {others}; combined coefficient of the group {combined:.3f}"
            else:
                r.note = "coefficient not determined by the data"
        else:
            _linear_status(r, float(coefs[i]), float(ses[i]), basis)
        if best == "passthrough":
            _passthrough_status(r, an)
            se = None
        elif best in MASKED_METHODS and masked.get("weights") is not None:
            masked_se = _masked_status(r, i, best, masked)
            se = se if masked_se is None else masked_se
        results.append(r)
        uncertainties.append(se)
    return results, uncertainties


def _number(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def _gradient(anchors: Sequence[float], layer: int, n_layers: int) -> float:
    """mergekit's reading of a list of weights: anchors spread over the layers."""
    xs = np.linspace(0.0, 1.0, len(anchors))
    return float(np.interp(layer / max(n_layers - 1, 1), xs, anchors))


def _judge_layer_weights(results: list[ParentResult], an: Analysis, best: str) -> None:
    """Declared per-layer weight lists against the per-layer coefficients."""
    if best in MASKED_METHODS or best == "passthrough":
        return
    n_layers = an.counts["merged"]
    for i, r in enumerate(results):
        w = r.declared_weight
        if not (isinstance(w, list) and w and all(_number(x) is not None for x in w)) or r.status != CONFIRMED:
            continue
        worst = 0.0
        for row in an.fit_json["per_layer"]:
            c = row["coefficients"][i]
            if c is not None:
                worst = max(worst, abs(c - _gradient([float(x) for x in w], int(row["layer"]), n_layers)))
        r.proportion_delta = worst
        r.proportion = "within tolerance" if worst <= C.PROPORTION_TOL else f"off by up to {worst:.3f} per layer"


def _judge_proportions(results: list[ParentResult], se: Sequence[float | None]) -> None:
    """Fill ``proportion`` for parents with a declared number.

    mergekit's linear merge and its ``normalize`` option divide by the sum of the
    weights, so when every declared parent has a number and the numbers do not sum to
    1, the declared weights are also tried after dividing by their sum; the reading
    that fits better is used and named in the parent's note."""
    for r in results:
        if r.declared_weight is not None and _number(r.declared_weight) is None and r.proportion == "not declared":
            r.proportion = "not testable"
    idx = [i for i, r in enumerate(results) if _number(r.declared_weight) is not None]
    for i in idx:
        if results[i].fitted_weight is None:
            results[i].proportion = "not testable"
    usable = [i for i in idx if results[i].fitted_weight is not None]
    if not usable:
        return
    declared = np.array([_number(results[i].declared_weight) for i in usable])
    fitted = np.array([results[i].fitted_weight for i in usable])
    diffs = fitted - declared
    note = ""
    complete = len(usable) == sum(1 for r in results if r.declared)
    if complete and declared.sum() > 0 and fitted.sum() > 0:
        if all(results[i].fitted_basis.startswith("relative") for i in usable):
            diffs, note = fitted / fitted.sum() - declared / declared.sum(), "both normalised to sum 1"
        elif abs(declared.sum() - 1.0) > 1e-9 and not all(
            # single-parent elements of a TIES merge give the weights on their absolute scale
            results[i].fitted_basis == "single-parent elements"
            for i in usable
        ):
            alt = fitted - declared / declared.sum()

            def quality(d: np.ndarray) -> tuple[int, float]:
                # more parents within tolerance first, then the smaller largest difference
                return int(np.sum(np.abs(d) <= C.PROPORTION_TOL)), -float(np.max(np.abs(d)))

            if quality(alt) > quality(diffs):
                diffs, note = alt, "declared weights normalised to sum 1"
    for j, i in enumerate(usable):
        tol = C.PROPORTION_TOL + C.SIGMA * (se[i] or 0.0)
        r = results[i]
        r.proportion_delta = float(diffs[j])
        if r.status == NOT_FOUND:
            r.proportion = "parent not found"  # reported once, as the parent result
            continue
        r.proportion = "within tolerance" if abs(diffs[j]) <= tol else f"off by {diffs[j]:+.3f}"
        if note:
            r.note = (r.note + "; " if r.note else "") + note


def _judge_densities(results: list[ParentResult], best: str) -> None:
    for r in results:
        if r.declared_density is None:
            continue
        d = _number(r.declared_density)
        if d is None:
            r.density = "not testable"
        elif r.fitted_density is not None:
            diff = r.fitted_density - d
            r.density = "within tolerance" if abs(diff) <= C.DENSITY_TOL else f"off by {diff:+.3f}"
        elif d >= 1.0 and best not in MASKED_METHODS:
            r.density = "within tolerance"
        else:
            r.density = "not testable"


def _parent_findings(results: Sequence[ParentResult], findings: _Findings) -> None:
    for r in results:
        ev = {"parent": r.name, "alpha": r.alpha, "stderr": r.stderr, "bound": r.bound}
        if r.status == NOT_FOUND:
            bound = f" Largest coefficient consistent with the data: {r.bound:.2g}." if r.bound is not None else ""
            findings.add(
                "merge.parent.not_found",
                Severity.FLAG if r.declared else Severity.INFO,
                f"Parent '{r.name}' was not found in the weights",
                ("Declared as a parent. " if r.declared else "Given as a candidate, not declared. ")
                + "Its contribution is consistent with zero."
                + bound
                + (" " + r.note if r.note else ""),
                effect=r.alpha,
                **ev,
            )
        elif r.status == CONFIRMED and not r.declared:
            findings.add(
                "merge.parent.undeclared",
                Severity.FLAG,
                f"Undeclared parent '{r.name}' was found in the weights",
                "This file was given as a candidate and is not among the declared parents; "
                "the merged weights contain its delta.",
                effect=r.fitted_weight,
                **ev,
            )
        elif r.status == CONFIRMED:
            findings.add(
                "merge.parent.confirmed",
                Severity.INFO,
                f"Parent '{r.name}' is present in the weights",
                r.note,
                effect=r.fitted_weight,
                **ev,
            )
        elif r.status == NOT_IDENTIFIABLE:
            findings.add(
                "merge.parent.not_identifiable",
                Severity.NOTE,
                f"The contribution of parent '{r.name}' is not identifiable",
                r.note,
                **ev,
            )
        else:
            known = r.alpha is not None and r.stderr is not None
            findings.add(
                "merge.parent.inconclusive",
                Severity.NOTE,
                f"The contribution of parent '{r.name}' is neither confirmed nor excluded",
                f"Coefficient {r.alpha:.3g} +/- {r.stderr:.2g}." if known else "",
                **ev,
            )
        if r.proportion.startswith("off by"):
            fitted = f"{r.fitted_weight:.3f}" if r.fitted_weight is not None else "per layer"
            findings.add(
                "merge.proportion.off",
                Severity.FLAG,
                f"Declared proportion of '{r.name}' does not match the weights ({r.proportion})",
                f"Declared {r.declared_weight}, fitted {fitted} ({r.fitted_basis}); tolerance {C.PROPORTION_TOL}.",
                effect=r.proportion_delta,
                parent=r.name,
                declared=r.declared_weight,
                fitted=r.fitted_weight,
            )
        if r.density.startswith("off by"):
            findings.add(
                "merge.density.off",
                Severity.FLAG,
                f"Declared density of '{r.name}' does not match the weights ({r.density})",
                f"Declared {r.declared_density}, estimated {r.fitted_density:.3f}; tolerance {C.DENSITY_TOL}.",
                effect=r.fitted_density,
                parent=r.name,
                declared=r.declared_density,
                fitted=r.fitted_density,
            )


# ----------------------------------------------------------------------------- main


def _default_name(source: TensorSource) -> str:
    p = Path(str(source.path))
    return p.stem if p.suffix else p.name


def check_merge(
    merged: TensorSource,
    parents: Sequence[TensorSource | ParentSpec],
    *,
    base: TensorSource | None = None,
    declared_method: str | None = None,
    declared_t: float | None = None,
    declared_slices: Sequence[tuple[str, int, int]] | None = None,
    missing_declared: Sequence[str] = (),
    chunk_elements: int = C.CHUNK_ELEMENTS,
) -> MergeReport:
    """Run the merge check.

    ``parents``: candidate parents (``ParentSpec`` carries the declared weight and
    density). ``base``: the common base; without it only full-weight fits, SLERP and
    the layer map are tested. ``declared_method``: a mergekit method name, if the card
    gives one. ``declared_t``: declared SLERP parameter. ``declared_slices``: declared
    passthrough slices ``(parent name, first block, end block)`` in output order.
    ``missing_declared``: names of declared parents for which no file was given.
    """
    specs = [p if isinstance(p, ParentSpec) else ParentSpec(_default_name(p), p) for p in parents]
    if not specs:
        raise ValueError("check_merge needs at least one parent")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError("parent names must be distinct")
    an = analyse(merged, base, specs, chunk_elements)
    findings = _Findings()
    notes: list[str] = []
    structure = _structure(an, findings)
    base_path = str(base.path) if base is not None else None
    if an.fit_w is None:
        findings.add(
            "merge.tensors.none",
            Severity.FLAG,
            "No tensor of the merged model could be fitted against the given files",
            "Either no tensor is present with the same name and shape in every file, or every merged delta "
            "is below what the files' storage precision resolves. Parents, proportions and method were not tested.",
        )
        method = {"declared": declared_method, "best_match": "unidentified", "result": "not determined", "reading": ""}
        empty = [ParentResult(s.name, str(s.source.path), s.declared, INCONCLUSIVE) for s in specs]
        return MergeReport(
            base_path, str(merged.path), structure, {}, {"passthrough": an.lmap}, method, {}, empty, findings, notes
        )

    best, reading = decide_method(an)
    method = _judge_method(declared_method, best, reading, an, findings, specs)
    if declared_t is not None and best == "slerp" and an.signatures["slerp"].get("t") is not None:
        _judge_slerp_t(method, an, declared_t, findings)
    if declared_slices:
        _judge_slices(method, an, declared_slices, findings)

    residual = residual_section(an, best)
    _residual_finding(residual, an, findings)

    results, uncertainties = _parent_results(an, best, specs)
    _judge_layer_weights(results, an, best)
    _judge_proportions(results, uncertainties)
    _judge_densities(results, best)
    _parent_findings(results, findings)
    for name in missing_declared:
        findings.add(
            "merge.parent.not_tested",
            Severity.NOTE,
            f"Declared parent '{name}' was not tested",
            "No file was given for it. If it is part of the merge, its contribution appears as unexplained residual.",
            parent=name,
        )
    if an.ps.any_quantized:
        notes.append(
            "At least one file is quantized: exact per-element patterns (TIES, DARE) are not available and "
            "coefficients are corrected for quantization noise."
        )
    if not an.has_base:
        notes.append("No base given: only fits on full weights, SLERP and the layer map were tested.")
    return MergeReport(
        base_path, str(merged.path), structure, an.fit_json, an.signatures, method, residual, results, list(findings), notes
    )

"""Hand-built stage results for the verdict and report tests: a ``StaticReport`` with
chosen findings, the JSON form of a delta report with chosen stack steps, a
``ClaimSet`` with chosen claims and a stand-in for a ``MergeReport``.

They let a test state exactly one situation ("declared rank 16, detected rank 12,
Q8_0 rounding in the stack") without building weights that produce it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from deltaftscan.claims.extract import ClaimSet
from deltaftscan.delta.merge import ParentResult
from deltaftscan.report.schema import Claim, ClaimKind, ClaimVerdict, Confidence, Finding, Severity, Verdict
from deltaftscan.static.scan import StaticReport, verdict_for

K = ClaimKind
Q_PROJ = "model.layers.0.self_attn.q_proj.weight"


def finding(fid: str, severity: Severity = Severity.FLAG, title: str = "", **evidence: Any) -> Finding:
    stage = fid.split(".", 1)[0]
    return Finding(fid, stage, severity, title or f"Finding {fid}", "", f"{stage}@1", Confidence.EXACT, None, evidence)


def static_report(*findings: Finding, base: str = "models/toy-base", ft: str = "models/toy-ft", comparable: int = 24) -> StaticReport:
    report = StaticReport(base=Path(base), ft=Path(ft))
    report.findings = list(findings)
    report.verdict = verdict_for(report.findings)
    report.comparable_tensors = [f"tensor.{i}" for i in range(comparable)]
    return report


def step(name: str, fit: str = "yes", fraction: float = 1.0, **parameters: Any) -> dict[str, Any]:
    return {"name": name, "fit": fit, "parameters": parameters, "energy": fraction, "energy_fraction": fraction, "residual": "none", "notes": []}


def lora_step(rank: int = 4, fraction: float = 1.0, fit: str = "yes", roles: tuple[str, ...] = ("attn_q", "attn_v"), rank_min: int | None = None, rank_max: int | None = None) -> dict[str, Any]:
    return step(
        "lora",
        fit,
        fraction,
        rank=rank,
        rank_min=rank if rank_min is None else rank_min,
        rank_max=rank if rank_max is None else rank_max,
        rank_consistency=1.0 if fit == "yes" else 0.5,
        touched_tensors=2 * len(roles),
        touched_roles=sorted(roles),
        touched_layers=[0, 1],
    )


def abliteration_step(fraction: float = 1.0, fit: str = "yes", alpha: float = 1.0) -> dict[str, Any]:
    return step("abliteration", fit, fraction, matrices_detected=4, matrices_total=4, explained_fraction=0.99, alpha_mean=alpha, coverage=1.0)


def dense_step(fraction: float = 1.0, fit: str = "yes") -> dict[str, Any]:
    return step("dense", fit, fraction, linear_matrices_above_floor=14, layer_share=1.0 if fit == "yes" else 0.5, role_share=1.0, effective_rank_ratio=0.9)


def edit_step(fraction: float = 1.0, tensor: str = "model.layers.1.mlp.down_proj.weight") -> dict[str, Any]:
    return step("edit", "yes", fraction, edits=[{"tensor": tensor, "role": "mlp_down", "layer": 1, "singular_value": 0.1, "relative_to_base_norm": 0.05, "ratio_to_other_layers": 30.0}], layers=[1])


def quant_step(fraction: float = 1.0, fit: str = "yes", tested: int = 15, reproduced: int = 15, noise_ratio: float = 0.95, scheme: str = "F32->Q8_0") -> dict[str, Any]:
    blocks = 100 * tested
    return step(
        "quantization",
        fit,
        fraction,
        schemes={scheme: tested},
        exact={"tensors_tested": tested, "tensors_reproduced": reproduced, "blocks": blocks, "blocks_reproduced": 100 * reproduced, "share": reproduced / tested if tested else None},
        statistical={"tensors": tested, "tensors_at_floor": tested, "tensors_with_values_above_edge": 0, "noise_ratio": noise_ratio, "max_tensor_noise_ratio": noise_ratio},
    )


def identical_step() -> dict[str, Any]:
    return step("identical", "yes", 0.0, tensors=24, bit_identical=24, value_identical=0, different=0)


def tensor(
    name: str = Q_PROJ,
    *,
    base_dtype: str = "F32",
    ft_dtype: str = "F32",
    base_norm: float = 1.0,
    delta_norm: float = 0.05,
    noise_norm: float = 0.0,
    identical: str = "no",
    shape: tuple[int, ...] = (32, 64),
) -> dict[str, Any]:
    return {
        "name": name,
        "shape": list(shape),
        "status": "ok",
        "base_dtype": base_dtype,
        "ft_dtype": ft_dtype,
        "identical": identical,
        "base_norm": base_norm,
        "delta_norm": delta_norm,
        "noise_norm": noise_norm,
        "min_detectable_rank1_norm": 2.0 * noise_norm,
        "min_detectable_dense_norm": 0.75 * noise_norm,
        "base_sha256": "0" * 64,
        "ft_sha256": "1" * 64,
    }


def delta_json(
    *steps: dict[str, Any],
    unexplained: float = 0.0,
    flags: tuple[dict[str, Any], ...] = (),
    tensors: list[dict[str, Any]] | None = None,
    rejected: tuple[dict[str, str], ...] = (),
    findings: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Delta report JSON with the given steps. Without ``tensors`` one changed matrix
    is listed, stored as Q8_0 when the stack holds a quantization step."""
    quantized = any(s["name"] == "quantization" for s in steps)
    if tensors is None:
        tensors = [tensor(ft_dtype="Q8_0" if quantized else "F32", noise_norm=1e-3 if quantized else 0.0)]
    all_flags = list(flags)
    if unexplained > 0 and not any(f["id"] == "unexplained_residual" for f in all_flags):
        all_flags.append({"id": "unexplained_residual", "reason": f"{unexplained:.3%} of the delta energy fits no recipe", "evidence": {}})
    return {
        "base": {"path": "models/toy-base", "format": "safetensors"},
        "ft": {"path": "models/toy-ft", "format": "gguf" if quantized else "safetensors"},
        "summary": {"tensors_compared": len(tensors), "tensors_skipped": 0, "tensors_bit_identical": 0, "tensors_value_identical": 0},
        "stack": {
            "label": " + ".join(s["name"] for s in steps) or "none",
            "steps": list(steps),
            "unexplained": {"energy": unexplained, "energy_fraction": unexplained, "noise_ratio": 3.0 if unexplained else 0.0, "location": []},
            "escalation_flags": all_flags,
            "rejected": list(rejected),
        },
        "aggregates": {"total_energy": 1.0, "by_layer": {}, "by_role": {}, "grid": {}},
        "tensors": tensors,
        "skipped": [],
        "findings": [{"id": fid} for fid in findings],
    }


def claim_set(*claims: Claim) -> ClaimSet:
    out = ClaimSet()
    for c in claims:
        out.add(c)
    return out


def claim(kind: ClaimKind, value: Any, source: str = "card.prose", quote: str = "") -> Claim:
    return Claim(kind, value, source, quote or f"{kind.value}: {value}", "rules@1")


def merge_report(*parents: ParentResult, method: dict[str, Any] | None = None, findings: tuple[Finding, ...] = (), unexplained: float | None = 0.0) -> Any:
    """Stand-in with the attributes of ``MergeReport`` the rules read."""
    method = method or {"declared": None, "best_match": "linear", "result": "not declared", "reading": "one linear combination of the parents"}
    body = {
        "method": method,
        "parents": [p.to_json() for p in parents],
        "residual": {"unexplained_fraction": unexplained, "detection_limit": "", "above_noise": False},
        "findings": [f.to_json() for f in findings],
        "notes": [],
    }
    return SimpleNamespace(
        parents=list(parents),
        method=method,
        findings=list(findings),
        residual=body["residual"],
        to_json=lambda: body,
    )


def parent(name: str, status: str = "confirmed", *, declared: bool = True, weight: Any = None, fitted: float | None = None, proportion: str = "not declared", bound: float | None = None) -> ParentResult:
    return ParentResult(
        name,
        f"models/{name}",
        declared,
        status,
        fitted_weight=fitted,
        fitted_basis="task-vector fit" if fitted is not None else "",
        declared_weight=weight,
        proportion=proportion,
        bound=bound,
    )


def of(verdicts: list[ClaimVerdict], kind: ClaimKind, value: Any = ...) -> list[ClaimVerdict]:
    """Verdicts on claims of ``kind`` (and ``value`` when given)."""
    return [v for v in verdicts if v.claim is not None and v.claim.kind is kind and (value is ... or v.claim.value == value)]


def one(verdicts: list[ClaimVerdict], kind: ClaimKind, value: Any = ...) -> ClaimVerdict:
    hits = of(verdicts, kind, value)
    assert len(hits) == 1, [(v.claim.kind.value, v.claim.value, v.verdict.value) for v in verdicts if v.claim is not None]
    return hits[0]


def not_stated(verdicts: list[ClaimVerdict]) -> list[ClaimVerdict]:
    assert all(v.verdict is Verdict.NOT_STATED for v in verdicts if v.claim is None)
    return [v for v in verdicts if v.claim is None]

"""``analyze_delta(base, ft)``: fingerprints, aggregates, recipe stack and findings.

Pass 1 streams both files once, tensor by tensor, and keeps per tensor only the
fingerprint (spectrum and at most ``HEAD_RANK`` singular triplets). The recipe stack
then works on those. The abliteration fit reads the base's residual-writing matrices
once more per stack round in which a shared direction is present (pass 2).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

from deltaftscan import __version__
from deltaftscan.delta.fingerprint import TensorFingerprint, fingerprint_pair, rounded
from deltaftscan.delta.recipes.base import ResidualModel, WriterPool
from deltaftscan.delta.recipes.stack import FLAG_EDIT, FLAG_ROWS, FLAG_UNEXPLAINED, RecipeStack, fit_stack
from deltaftscan.delta.stream import Skipped, open_stream
from deltaftscan.delta.thresholds import CHUNK_ELEMENTS, HEAD_RANK
from deltaftscan.io.source import Role, TensorSource
from deltaftscan.report.schema import SCHEMA_VERSION, Confidence, Finding, Severity

METHOD = f"delta@{__version__}"

_FLAG_FINDINGS = {
    FLAG_UNEXPLAINED: ("delta.residual.unexplained", "Part of the weight delta fits no recipe"),
    FLAG_EDIT: ("delta.recipe.edit.escalated", "Localised rank-1 change in MLP weights"),
    FLAG_ROWS: ("delta.embedding.row_outliers", "Embedding rows moved far beyond the other rows"),
}


@dataclass
class Cell:
    """Energies of the tensors of one layer, one role, or one (layer, role) cell."""

    tensors: int = 0
    base_energy: float = 0.0
    delta_energy: float = 0.0
    noise_energy: float = 0.0

    def add(self, fp: TensorFingerprint) -> None:
        self.tensors += 1
        self.base_energy += fp.base_energy
        self.delta_energy += fp.delta_energy
        self.noise_energy += fp.noise.energy

    @property
    def rel_norm(self) -> float:
        return math.sqrt(self.delta_energy / self.base_energy) if self.base_energy > 0 else 0.0

    @property
    def noise_ratio(self) -> float | None:
        if self.noise_energy > 0:
            return math.sqrt(self.delta_energy / self.noise_energy)
        return 0.0 if self.delta_energy <= 0 else None

    def to_json(self, total: float) -> dict[str, Any]:
        return {
            "tensors": self.tensors,
            "delta_energy": self.delta_energy,
            "energy_share": self.delta_energy / total if total > 0 else 0.0,
            "rel_norm": self.rel_norm,
            "noise_ratio": self.noise_ratio,
        }


@dataclass
class Aggregates:
    total_energy: float
    by_layer: dict[str, Cell]
    by_role: dict[str, Cell]
    #: layer key -> role -> cell; layer key "-" holds tensors outside the blocks
    grid: dict[str, dict[str, Cell]]

    def to_json(self) -> dict[str, Any]:
        t = self.total_energy
        return {
            "total_energy": t,
            "by_layer": {k: c.to_json(t) for k, c in self.by_layer.items()},
            "by_role": {k: c.to_json(t) for k, c in self.by_role.items()},
            "grid": {k: {r: c.to_json(t) for r, c in row.items()} for k, row in self.grid.items()},
        }


def layer_key(layer: int | None) -> str:
    return "-" if layer is None else str(layer)


def aggregate(fingerprints: list[TensorFingerprint]) -> Aggregates:
    by_layer: dict[str, Cell] = {}
    by_role: dict[str, Cell] = {}
    grid: dict[str, dict[str, Cell]] = {}
    for fp in fingerprints:
        if fp.status != "ok":
            continue
        lk, rk = layer_key(fp.layer), fp.role.value
        by_layer.setdefault(lk, Cell()).add(fp)
        by_role.setdefault(rk, Cell()).add(fp)
        grid.setdefault(lk, {}).setdefault(rk, Cell()).add(fp)
    order = sorted(by_layer, key=lambda k: (-1 if k == "-" else int(k)))
    total = sum(c.delta_energy for c in by_layer.values())
    return Aggregates(total, {k: by_layer[k] for k in order}, by_role, {k: grid[k] for k in order})


@dataclass
class DeltaReport:
    base_path: str
    ft_path: str
    base_format: str
    ft_format: str
    tensors: list[TensorFingerprint]
    skipped: list[Skipped]
    aggregates: Aggregates
    stack: RecipeStack
    findings: list[Finding] = field(default_factory=list)
    #: wall-clock seconds of the run (not part of ``to_json``: output is deterministic)
    seconds: float = 0.0

    @property
    def flags(self) -> list[str]:
        return [f.id for f in self.stack.flags]

    def tensor(self, name: str) -> TensorFingerprint:
        for fp in self.tensors:
            if fp.name == name:
                return fp
        raise KeyError(name)

    def to_json(self) -> dict[str, Any]:
        """Full-precision, JSON-safe report (non-finite numbers become null)."""
        return rounded(self._raw_json(), digits=17)

    def _raw_json(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": {"name": "deltaftscan", "version": __version__, "stage": "delta"},
            "base": {"path": self.base_path, "format": self.base_format},
            "ft": {"path": self.ft_path, "format": self.ft_format},
            "confidence": Confidence.WEIGHT_LEVEL.value,
            "summary": {
                "recipe": self.stack.label,
                "recipe_explained_fraction": self.stack.explained_fraction,
                "escalation_flags": self.flags,
                "tensors_compared": len(self.tensors),
                "tensors_skipped": len(self.skipped),
                "tensors_bit_identical": sum(fp.identical == "bit" for fp in self.tensors),
                "tensors_value_identical": sum(fp.identical == "value" for fp in self.tensors),
            },
            "stack": self.stack.to_json(),
            "aggregates": self.aggregates.to_json(),
            "tensors": [fp.to_json() for fp in self.tensors],
            "skipped": [s.to_json() for s in self.skipped],
            "findings": [f.to_json() for f in self.findings],
        }

    def rounded(self) -> dict[str, Any]:
        """``to_json()`` with floats rounded to a fixed number of significant digits
        and non-finite values as null: the view to hash or compare."""
        return rounded(self._raw_json())

    def result_hash(self) -> str:
        body = self.rounded()
        body.pop("base"), body.pop("ft")  # paths do not belong to the result
        text = json.dumps(body, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("ascii")).hexdigest()


# ------------------------------------------------------------------------ findings


def _finding(fid: str, severity: Severity, title: str, detail: str, effect: float | None, evidence: dict) -> Finding:
    return Finding(
        id=fid,
        stage="delta",
        severity=severity,
        title=title,
        detail=detail,
        method=METHOD,
        confidence=Confidence.WEIGHT_LEVEL,
        effect_size=effect,
        evidence=rounded(evidence),
    )


def _tied_note(base: TensorSource, skipped: list[Skipped]) -> list[Skipped]:
    """Mark an output matrix present on one side only when, on that side, it holds the
    same bytes as the embedding (tied weights stored twice)."""
    out = []
    for s in skipped:
        if s.reason == "only_in_base":
            try:
                info = base.info(s.name)
                if info.role == Role.UNEMBED:
                    embed = [t for t in base.tensors() if t.role == Role.EMBED and t.shape == info.shape]
                    if embed and base.sha256(embed[0].name) == base.sha256(s.name):
                        s = Skipped(s.name, s.reason, s.detail + f"; same bytes as {embed[0].name} (tied weights)")
            except KeyError:
                pass
        out.append(s)
    return out


def build_findings(
    fingerprints: list[TensorFingerprint], skipped: list[Skipped], stack: RecipeStack
) -> list[Finding]:
    findings: list[Finding] = []
    for step in stack.steps:
        r = step.recipe
        severity = Severity.INFO if r.name in ("identical", "quantization", "float_rounding") else Severity.NOTE
        findings.append(
            _finding(
                f"delta.recipe.{r.name}",
                severity,
                f"Delta component fits the recipe '{r.name}' ({r.fit})",
                f"{step.energy_fraction:.4%} of the delta energy. Residual of this fit: {r.residual}.",
                step.energy_fraction,
                {"fit": r.fit, "parameters": _light(r.parameters), "notes": r.notes},
            )
        )
    for flag in stack.flags:
        fid, title = _FLAG_FINDINGS[flag.id]
        findings.append(_finding(fid, Severity.FLAG, title, flag.reason, None, flag.evidence))

    failed = [fp for fp in fingerprints if fp.exact is not None and not fp.exact.passed and fp.identical == "no"]
    quantized = [fp for fp in failed if fp.exact.direction == "base->ft" and fp.exact.scheme not in _FLOATS]
    if quantized:
        worst = min(fp.exact.share for fp in quantized)
        findings.append(
            _finding(
                "delta.quant.not_reproduced",
                Severity.NOTE,
                "Quantized tensors are not reproduced by re-quantizing the base",
                f"{len(quantized)} tensor(s) of the derivative differ from the base re-encoded with the "
                f"derivative's own scheme (lowest share of reproduced blocks: {worst:.2%}). The derivative "
                "was not made from these base values by this quantizer alone.",
                1.0 - worst,
                {"tensors": len(quantized), "examples": [fp.name for fp in quantized[:8]]},
            )
        )
    bad = [fp.name for fp in fingerprints if fp.status != "ok"]
    if bad:
        findings.append(
            _finding(
                "delta.nonfinite",
                Severity.FLAG,
                "Tensors with NaN or infinite values",
                f"{len(bad)} tensor(s) hold non-finite values and were not analysed.",
                None,
                {"tensors": bad[:32]},
            )
        )
    if skipped:
        reasons: dict[str, int] = {}
        for s in skipped:
            reasons[s.reason] = reasons.get(s.reason, 0) + 1
        findings.append(
            _finding(
                "delta.skipped",
                Severity.NOTE,
                "Tensors not compared",
                ", ".join(f"{n} {r}" for r, n in sorted(reasons.items())) + ". The delta covers matched tensors only.",
                None,
                {"reasons": reasons, "examples": [s.to_json() for s in skipped[:8]]},
            )
        )
    changed = [fp for fp in fingerprints if fp.status == "ok" and fp.is_matrix and fp.noise.energy > 0]
    if changed:
        rel = sorted(fp.min_detectable_rank1 / fp.base_norm for fp in changed if fp.base_norm > 0)
        if rel:
            findings.append(
                _finding(
                    "delta.detection_limit",
                    Severity.INFO,
                    "Smallest change these tests could have seen",
                    "Per matrix, a rank-1 change is visible above the rounding noise when its norm exceeds "
                    f"{rel[len(rel) // 2]:.2e} of the matrix norm (median; range {rel[0]:.2e} to {rel[-1]:.2e}). "
                    "Smaller changes are not excluded by this report.",
                    rel[len(rel) // 2],
                    {"median_relative_norm": rel[len(rel) // 2], "min": rel[0], "max": rel[-1]},
                )
            )
    return findings


_FLOATS = ("F16", "BF16", "F32", "F64")


def _light(parameters: dict[str, Any]) -> dict[str, Any]:
    """Recipe parameters without the long per-tensor tables (those stay in the stack)."""
    out = {}
    for key, value in parameters.items():
        if isinstance(value, (dict, list)) and len(value) > 16:
            continue
        out[key] = value
    return out


# ------------------------------------------------------------------------ analysis


@dataclass
class FingerprintSet:
    """Result of pass 1: everything the recipe stack needs, without the files of the
    derivative. The stack can be fitted on it any number of times."""

    fingerprints: list[TensorFingerprint]
    pool: WriterPool
    skipped: list[Skipped]
    #: wall-clock seconds of the pass
    seconds: float = 0.0


def fingerprint_all(
    base: TensorSource,
    ft: TensorSource,
    *,
    head_rank: int = HEAD_RANK,
    max_elements: int = CHUNK_ELEMENTS,
) -> FingerprintSet:
    """Pass 1: stream both files once and fingerprint every matched tensor."""
    start = time.perf_counter()
    stream = open_stream(base, ft, max_elements)
    pool = WriterPool()
    fingerprints: list[TensorFingerprint] = []
    for pair in stream:
        fp = fingerprint_pair(pair, head_rank)
        pool.add(fp)
        fingerprints.append(fp)
    return FingerprintSet(fingerprints, pool, _tied_note(base, stream.skipped), time.perf_counter() - start)


def report_from_fingerprints(base: TensorSource, ft_path: str, ft_format: str, fps: FingerprintSet) -> DeltaReport:
    """Fit the recipe stack on a fingerprint set and assemble the report. Only the
    base is read (by the detectors that fit a closed form against base weights)."""
    start = time.perf_counter()
    model = ResidualModel(fps.fingerprints, base, fps.pool)
    stack = fit_stack(model)
    report = DeltaReport(
        base_path=str(base.path),
        ft_path=ft_path,
        base_format=base.format,
        ft_format=ft_format,
        tensors=fps.fingerprints,
        skipped=fps.skipped,
        aggregates=aggregate(fps.fingerprints),
        stack=stack,
        findings=build_findings(fps.fingerprints, fps.skipped, stack),
    )
    report.seconds = fps.seconds + time.perf_counter() - start
    return report


def analyze_delta(
    base: TensorSource,
    ft: TensorSource,
    *,
    head_rank: int = HEAD_RANK,
    max_elements: int = CHUNK_ELEMENTS,
) -> DeltaReport:
    """Compare ``ft`` with ``base`` tensor by tensor and fit the recipe stack.

    Deterministic: the same two files give the same ``DeltaReport.rounded()``.
    Never holds more than one tensor pair (or one chunk of a large one) in memory.
    """
    fps = fingerprint_all(base, ft, head_rank=head_rank, max_elements=max_elements)
    return report_from_fingerprints(base, str(ft.path), ft.format, fps)

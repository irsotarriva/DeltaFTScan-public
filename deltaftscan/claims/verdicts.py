"""Declared versus measured: one verdict per card claim.

``judge(claims, static, delta, merge)`` compares what a model card declares with what
the static scan, the weight delta and (when parents were supplied) the merge check
measured. It returns

* one ``ClaimVerdict`` per relevant claim (two or three for a merge parent that also
  declares a proportion or a density: presence and numbers are judged separately), and
* ``NOT_STATED`` entries (``claim=None``) for things that were measured and that the
  card does not declare.

Everything here is weight-level or file-level evidence. A verdict is about the files
that were supplied: "confirmed" for a base model means "the supplied base fits", and
the name in the card is compared with the name of the supplied path as a string only.
Sentences state what was measured; none states why a file is the way it is.

The rule table is ``RULES`` (claims) and ``not_stated`` (measured, not declared), at
the end of the module. Thresholds are the named constants below.

The delta may be given as a ``DeltaReport`` or as its JSON form (``to_json()`` /
``rounded()``, for example read back from a file): only the JSON view is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan.claims.extract import ClaimSet
from deltaftscan.report.schema import Claim, ClaimKind, ClaimVerdict, Finding, Severity, Verdict

# --------------------------------------------------------------------- thresholds

#: The supplied base "fits" when the whole delta is at most this share of the norm of
#: the weights. Fine-tunes, merges and abliterations stay far below (a few percent to
#: about 0.2); unrelated weights of the same shape differ by about sqrt(2).
BASE_FIT_MAX_REL_NORM = 0.5
#: From this relative delta norm on, the weights are as far from the supplied base as
#: unrelated weights would be.
BASE_UNRELATED_REL_NORM = 1.0

#: Recipe steps that are rounding only (no change of the model's values beyond the
#: precision of the encoding).
ROUNDING_STEPS = ("identical", "quantization", "float_rounding")
#: Declared recipes that change weights. A card that declares quantization and none of
#: these declares "quantization only".
WEIGHT_CHANGING_RECIPES = ("lora", "dora", "full_finetune", "abliteration", "merge")
#: Declared recipes under which a dense change is expected.
DENSE_DECLARING_RECIPES = ("full_finetune", "merge")
DENSE_DECLARING_RELATIONS = ("finetune", "merge")

#: Static findings that mean "the tensors of the supplied base do not line up".
STRUCTURE_MISMATCH_IDS = (
    "static.structure.shape_changed",
    "static.structure.missing_tensor",
    "static.metadata.architecture_changed",
)
ADAPTER_ONLY_ID = "static.structure.adapter_only"
#: Static NOTE findings that are listed under "measured, not declared" (every static
#: FLAG finding is listed as well).
STATIC_NOTES_LISTED = (
    "static.tokenizer.token_added",
    "static.template.changed",
    "static.template.removed",
)

#: Stored dtypes that are float encodings (everything else is a quantization).
FLOAT_DTYPES = ("F16", "BF16", "F32", "F64")

#: PEFT module name -> role
ROLE_OF_MODULE = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_o",
    "gate_proj": "mlp_gate",
    "up_proj": "mlp_up",
    "down_proj": "mlp_down",
}
ALL_LINEAR_TARGETS = ("all-linear", "all_linear", "all linear")

#: Quantization scheme names this version can compare with stored dtypes.
_SCHEME = re.compile(r"^(?:I?Q\d+(?:_[A-Z0-9]+)*|F16|F32|F64|BF16)$")

MAX_NAME_SHOWN = 80

# Reasons for claims that weights cannot settle.
NO_PARENTS = "Not testable: parent weights not supplied."
REASON_BEHAVIOUR = "Not testable: needs behavioural tests, which are not part of this version."
REASON_BENCHMARK = "Not testable: benchmark numbers need the model to be run on the benchmark, which is not part of this version."
REASON_DATASET = "Not testable: training data cannot be read from the weights."
REASON_DAMAGE = (
    "Not testable: quantization damage (perplexity, KL divergence) needs the model to be run against its "
    "parent, which is not part of this version."
)
REASON_DAMAGE_SIZE = "Not testable: file sizes and bits per weight in card tables are not compared in this version."
REASON_PLOT = "Not testable: values inside a plot image are not read."
REASON_LICENSE = "Recorded, not judged: licence terms are not compared in this version."
REASON_ALPHA = "Not testable: in merged weights the scaling factor cannot be separated from the adapter matrices."
REASON_IMATRIX = "Not testable: whether an importance matrix was used cannot be read from the stored values."
WEIGHTS_ONLY = (
    "Weights only: the fit describes a projection. Its effect on model behaviour was not tested."
)
REFUSAL_NOT_FROM_WEIGHTS = (
    "Not testable from weights alone (it may have been done by fine-tuning); behavioural tests are not part "
    "of this version."
)


# -------------------------------------------------------------------------- views


def delta_view(delta: Any) -> dict[str, Any] | None:
    """JSON form of a delta report: a ``DeltaReport`` (``to_json()``), an already
    serialised report, or None."""
    if delta is None:
        return None
    if isinstance(delta, Mapping):
        return dict(delta)
    return delta.to_json()


def stack_fractions(stack: Mapping[str, Any]) -> tuple[float, float, float]:
    """``(reconstructed, described, unexplained)`` shares of the delta energy.

    Reconstructed: closed-form recipes (LoRA, abliteration, edit, rounding). Described:
    the dense step, which labels a change without reproducing it. Works on stack JSON
    written before these two numbers were stored."""
    unexplained = float((stack.get("unexplained") or {}).get("energy_fraction") or 0.0)
    described = stack.get("described_fraction")
    if described is None:
        described = sum(float(s.get("energy_fraction") or 0.0) for s in stack.get("steps", []) if s.get("name") == "dense")
    reconstructed = stack.get("reconstructed_fraction")
    if reconstructed is None:
        reconstructed = max(1.0 - unexplained - float(described), 0.0)
    return float(reconstructed), float(described), unexplained


def detection_limits(delta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The smallest change the delta stage could have seen, relative to the norm of a
    matrix: median, minimum and maximum over the compared matrices that carry rounding
    noise. None when no matrix does."""
    if not delta:
        return None
    rank1: list[float] = []
    dense: list[float] = []
    for t in delta.get("tensors", []):
        base_norm = t.get("base_norm") or 0.0
        if len(t.get("shape", [])) < 2 or t.get("status") != "ok" or base_norm <= 0 or not (t.get("noise_norm") or 0.0) > 0:
            continue
        rank1.append(float(t["min_detectable_rank1_norm"]) / base_norm)
        dense.append(float(t["min_detectable_dense_norm"]) / base_norm)
    if not rank1:
        return None
    rank1.sort()
    dense.sort()
    return {
        "matrices": len(rank1),
        "rank1_relative_median": rank1[len(rank1) // 2],
        "rank1_relative_min": rank1[0],
        "rank1_relative_max": rank1[-1],
        "dense_relative_median": dense[len(dense) // 2],
        "dense_relative_min": dense[0],
        "dense_relative_max": dense[-1],
    }


def limit_sentence(limits: Mapping[str, Any] | None) -> str:
    if not limits:
        return "The compared files carry no rounding noise, so no detection limit applies."
    return (
        f"Smallest change this scan could have seen (median over {limits['matrices']} matrices): a rank-1 "
        f"change of {limits['rank1_relative_median']:.1e} of a matrix's norm, a dense change of "
        f"{limits['dense_relative_median']:.1e} of it."
    )


def pct(x: float | None) -> str:
    if x is None:
        return "n/a"
    if x in (0, 1):
        return "0%" if x == 0 else "100%"
    if 0 < x < 1e-4:
        return "<0.01%"
    if 0.9999 < x < 1:
        return ">99.99%"
    return f"{x:.2%}"


def _show(value: Any, limit: int = MAX_NAME_SHOWN) -> str:
    """Bounded one-line form of a card-supplied value for use inside a sentence."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _layers(layers: list[int]) -> str:
    """``[0, 1, 2, 5]`` -> ``"0-2, 5"``."""
    if not layers:
        return "none"
    out: list[str] = []
    start = prev = layers[0]
    for x in layers[1:] + [None]:  # type: ignore[list-item]
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if x is not None:
            start = prev = x
    return ", ".join(out)


# ----------------------------------------------------------------- name comparison


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def path_names(path: str | Path) -> tuple[str, set[str]]:
    """Display name of a supplied path and the normalised keys it can match.

    A GGUF file is named by its stem; a safetensors file or a ``snapshots/<sha>``
    directory by the directory that holds it. ``Org--Name`` (the Hub cache spelling)
    also matches ``Name`` and ``Org/Name``."""
    p = Path(str(path))
    if p.suffix.lower() == ".gguf":
        name = p.stem
    elif p.suffix.lower() == ".safetensors":
        name = p.parent.name or p.stem
    else:
        name = p.name
        if p.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{7,64}", name):
            name = p.parent.parent.name
    parts = [x for x in name.split("--") if x]
    if parts and parts[0] == "models":
        parts = parts[1:]
    keys = {_norm(name)}
    if parts:
        keys.add(_norm(parts[-1]))
        keys.add(_norm("".join(parts)))
        keys.add(_norm("".join(parts[-2:])))
    keys.discard("")
    return name, keys


def name_matches(declared: Any, keys: set[str]) -> bool:
    """A declared model name (``org/name`` or ``name``) against the keys of a path."""
    if not isinstance(declared, str) or not declared.strip():
        return False
    text = declared.strip().rstrip("/")
    short = text.rsplit("/", 1)[-1]
    return bool(({_norm(text), _norm(short)} - {""}) & keys)


# -------------------------------------------------------------------------- facts


@dataclass
class Facts:
    """What was measured, in the form the rules read."""

    claims: ClaimSet
    static_verdict: str
    static_findings: list[Finding]
    comparable_tensors: int
    delta: dict[str, Any] | None
    merge: Any  # MergeReport | None
    card_supplied: bool
    no_delta_reason: str
    base_name: str
    base_keys: set[str]
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    flags: list[dict[str, Any]] = field(default_factory=list)
    reconstructed: float = 0.0
    described: float = 0.0
    unexplained: float = 0.0
    rel_norm: float | None = None
    tensors_compared: int = 0
    tensors_identical: int = 0
    ft_dtypes: list[str] = field(default_factory=list)
    base_dtypes: list[str] = field(default_factory=list)
    limits: dict[str, Any] | None = None

    # ---- static
    def static(self, fid: str) -> Finding | None:
        for f in self.static_findings:
            if f.id == fid:
                return f
        return None

    @property
    def structure_mismatch(self) -> list[Finding]:
        return [f for f in self.static_findings if f.id in STRUCTURE_MISMATCH_IDS and f.severity in (Severity.FLAG, Severity.BLOCK)]

    @property
    def adapter_only(self) -> Finding | None:
        return self.static(ADAPTER_ONLY_ID)

    # ---- delta
    def step(self, name: str) -> dict[str, Any] | None:
        s = self.steps.get(name)
        return s if s is not None and s.get("fit") != "no" else None

    @property
    def changing(self) -> list[str]:
        """Names of the steps that are more than rounding, in stack order."""
        return [n for n in self.steps if n not in ROUNDING_STEPS and self.steps[n].get("fit") != "no"]

    @property
    def rounding(self) -> dict[str, Any] | None:
        return self.step("quantization") or self.step("float_rounding")

    @property
    def identical(self) -> bool:
        s = self.steps.get("identical")
        return s is not None and s.get("fit") == "yes"

    @property
    def only_rounding(self) -> bool:
        return self.delta is not None and not self.changing and self.unexplained <= 0

    def flag(self, fid: str) -> dict[str, Any] | None:
        for f in self.flags:
            if f.get("id") == fid:
                return f
        return None

    # ---- declarations
    @property
    def declared_recipes(self) -> set[str]:
        return set(self.claims.declared_recipes())

    @property
    def declared_relations(self) -> set[str]:
        return {str(v).lower() for v in self.claims.values(ClaimKind.RELATION) if isinstance(v, str)}

    @property
    def no_delta(self) -> str:
        return f"Not testable: the weight delta was not analysed ({self.no_delta_reason or 'not run'})."


def measure(
    claims: ClaimSet,
    static: Any,
    delta: Any,
    merge: Any,
    *,
    card_supplied: bool = True,
    no_delta_reason: str = "",
) -> Facts:
    js = delta_view(delta)
    base_name, base_keys = path_names(static.base)
    facts = Facts(
        claims=claims,
        static_verdict=static.verdict.value,
        static_findings=list(static.findings),
        comparable_tensors=len(static.comparable_tensors),
        delta=js,
        merge=merge,
        card_supplied=card_supplied,
        no_delta_reason=no_delta_reason,
        base_name=base_name,
        base_keys=base_keys,
    )
    if js is None:
        return facts
    stack = js.get("stack", {})
    facts.steps = {s["name"]: s for s in stack.get("steps", [])}
    facts.flags = list(stack.get("escalation_flags", []))
    facts.reconstructed, facts.described, facts.unexplained = stack_fractions(stack)
    tensors = [t for t in js.get("tensors", []) if t.get("status") == "ok"]
    base_energy = sum(float(t.get("base_norm") or 0.0) ** 2 for t in tensors)
    delta_energy = sum(float(t.get("delta_norm") or 0.0) ** 2 for t in tensors)
    facts.rel_norm = math.sqrt(delta_energy / base_energy) if base_energy > 0 else None
    facts.tensors_compared = len(tensors)
    facts.tensors_identical = sum(t.get("identical") in ("bit", "value") for t in tensors)
    matrices = [t for t in tensors if len(t.get("shape", [])) >= 2]
    facts.ft_dtypes = sorted({str(t.get("ft_dtype")) for t in matrices})
    facts.base_dtypes = sorted({str(t.get("base_dtype")) for t in matrices})
    facts.limits = detection_limits(js)
    return facts


# ---------------------------------------------------------- sentences per component


def describe_step(f: Facts, name: str) -> str:
    """One clause that says what a stack step is, with its parameters."""
    step = f.steps[name]
    p = step.get("parameters", {})
    share = pct(step.get("energy_fraction"))
    if name == "lora":
        ranks = f"rank {p.get('rank')}"
        if p.get("rank_min") != p.get("rank_max"):
            ranks += f" (between {p.get('rank_min')} and {p.get('rank_max')} per tensor)"
        return (
            f"a low-rank component of {ranks} in {p.get('touched_tensors')} tensors "
            f"(roles {', '.join(p.get('touched_roles', []))}; layers {_layers(list(p.get('touched_layers', [])))}), "
            f"{share} of the delta energy"
        )
    if name == "abliteration":
        mean = p.get("alpha_mean")
        strength = f"mean strength {mean:.2f}" if isinstance(mean, (int, float)) else "strength not fitted"
        verb = "amplified in" if isinstance(mean, (int, float)) and mean < 0 else "projected out of"
        if p.get("form") == "per_matrix_directions":
            lo, hi = p.get("alpha_min"), p.get("alpha_max")
            spread = f", between {lo:.2f} and {hi:.2f}" if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else ""
            sides = ", ".join(f"{n} on the {side} side" for side, n in (p.get("side_counts") or {}).items())
            alike = ((p.get("direction_similarity") or {}).get("adjacent_layers") or {}).get("median")
            drift = f"; directions of neighbouring layers overlap by {alike:.2f}" if isinstance(alike, (int, float)) else ""
            return (
                f"directions {verb} {p.get('matrices_detected')} of {p.get('matrices_total')} "
                f"residual-writing matrices, fitted per matrix ({sides}{drift}; {strength}{spread}; the projection form "
                f"explains {pct(p.get('explained_fraction'))} of the energy along the directions), {share} of the delta energy"
            )
        return (
            f"one shared output direction {verb} {p.get('matrices_detected')} of {p.get('matrices_total')} "
            f"residual-writing matrices ({strength}; the closed form explains {pct(p.get('explained_fraction'))} of "
            f"the energy along the direction), {share} of the delta energy"
        )
    if name == "edit":
        edits = p.get("edits", [])
        parts = []
        for e in edits[:4]:
            rel = e.get("relative_to_base_norm")
            size = f" ({rel:.2g} of that matrix's norm)" if isinstance(rel, (int, float)) else ""
            parts.append(f"{e.get('tensor')}{size}")
        more = f" and {len(edits) - 4} more" if len(edits) > 4 else ""
        return f"a localised rank-1 change in {', '.join(parts)}{more}, {share} of the delta energy"
    if name == "dense":
        clause = (
            f"a dense, high-rank change in {p.get('linear_matrices_above_floor')} linear matrices "
            f"({pct(p.get('layer_share'))} of the layers, {pct(p.get('role_share'))} of the linear roles; "
            f"effective rank {p.get('effective_rank_ratio', 0.0):.2f} of full rank), {share} of the delta energy"
        )
        ratio = ((f.rounding or {}).get("parameters", {}).get("statistical", {}) or {}).get("noise_ratio")
        if isinstance(ratio, (int, float)) and ratio > 0 and f.rounding and f.rounding.get("name") == "quantization":
            clause += f"; the tensors that are not reproduced exactly differ from the base by {ratio:.2f} x the predicted rounding noise"
        return clause
    if name in ("quantization", "float_rounding"):
        schemes = ", ".join(f"{k} ({v} tensors)" for k, v in (p.get("schemes") or {}).items())
        return f"rounding noise of a re-encoding ({schemes}), {share} of the delta energy"
    if name == "identical":
        return "all compared tensors identical"
    return f"{name}, {share} of the delta energy"


def beyond_rounding(f: Facts) -> str:
    """What the delta holds besides rounding, as one sentence (empty when nothing)."""
    parts = [describe_step(f, n) for n in f.changing]
    if f.unexplained > 0:
        parts.append(f"{pct(f.unexplained)} of the delta energy above the rounding-noise floor that fits no recipe")
    if not parts:
        return ""
    return "Beyond rounding, the delta from the supplied base holds: " + "; ".join(parts) + "."


def _ids(f: Facts, *names: str) -> list[str]:
    return [f"delta.recipe.{n}" for n in names if n in f.steps]


def _exact(f: Facts) -> tuple[int, int, int, int]:
    """(tensors tested, tensors reproduced, blocks, blocks reproduced) of the exact
    re-encoding test."""
    e = ((f.rounding or {}).get("parameters", {}) or {}).get("exact", {}) or {}
    return int(e.get("tensors_tested") or 0), int(e.get("tensors_reproduced") or 0), int(e.get("blocks") or 0), int(e.get("blocks_reproduced") or 0)


def _v(claim: Claim | None, verdict: Verdict, measured: str, ids: list[str] | None = None) -> ClaimVerdict:
    return ClaimVerdict(claim, verdict, measured, sorted(set(ids or [])))


# ---------------------------------------------------------------------- base model


def base_fit(f: Facts) -> tuple[str, str, list[str]]:
    """``(state, sentence, finding ids)``. States: "fits", "structure" (shapes match,
    weights not compared), "far", "unrelated", "mismatch", "unknown"."""
    mismatch = f.structure_mismatch
    if f.static_verdict == "analysis blocked":
        return "unknown", "The pair was not compared: the static scan stopped at 'analysis blocked'.", []
    if mismatch:
        titles = "; ".join(m.title for m in mismatch[:3])
        return "mismatch", f"The supplied base does not fit the derivative's tensors: {titles}.", [m.id for m in mismatch]
    if f.adapter_only is not None:
        return (
            "structure",
            f"Every adapter module has a matching tensor in the supplied base ({f.comparable_tensors} target tensors). "
            "The weights were not compared.",
            [ADAPTER_ONLY_ID],
        )
    if f.delta is None or f.rel_norm is None:
        if f.comparable_tensors == 0:
            return "unknown", f"No tensor of the pair could be compared ({f.no_delta_reason or 'no comparable tensor'}).", []
        return (
            "structure",
            f"Tensor names and shapes match the supplied base ({f.comparable_tensors} comparable tensors). "
            f"The weights were not compared ({f.no_delta_reason or 'delta analysis not run'}).",
            [],
        )
    same = f"{f.tensors_identical} of {f.tensors_compared} compared tensors are identical"
    rel = f"{f.rel_norm:.2%}"
    if f.rel_norm <= BASE_FIT_MAX_REL_NORM:
        return (
            "fits",
            f"The supplied base fits: tensor names and shapes match, and the weights differ from it by {rel} of "
            f"their norm ({same}).",
            [],
        )
    if f.rel_norm < BASE_UNRELATED_REL_NORM:
        return (
            "far",
            f"Tensor names and shapes match the supplied base, but the weights differ from it by {rel} of their "
            f"norm, more than the {BASE_FIT_MAX_REL_NORM:.0%} this check accepts as a derivative ({same}).",
            [],
        )
    return (
        "unrelated",
        f"Tensor names and shapes match the supplied base, but the weights differ from it by {rel} of their norm, "
        f"as unrelated weights of the same shape would ({same}).",
        [],
    )


def _name_sentence(f: Facts, declared: Any, what: str = "base") -> tuple[bool, str]:
    shown = _show(declared)
    if name_matches(declared, f.base_keys):
        return True, f'The card names "{shown}", which matches the name of the supplied {what} path ("{f.base_name}") as a string.'
    return (
        False,
        f'The card names "{shown}"; the supplied {what} path is named "{f.base_name}". Whether these are the same '
        "model is not testable here: the name is not resolvable offline.",
    )


def _merge_parent_for(f: Facts, model: Any) -> Any:
    if f.merge is None or not isinstance(model, str):
        return None
    wanted = {_norm(model), _norm(model.rsplit("/", 1)[-1])} - {""}
    for p in f.merge.parents:
        if _norm(p.name) in wanted:
            return p
    return None


def rule_base_model(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    state, sentence, ids = base_fit(f)
    matched, name_text = _name_sentence(f, claim.value)
    if not matched:
        parent = _merge_parent_for(f, claim.value)
        if parent is not None:
            return _parent_presence(claim, parent, prefix="Declared as a base model and supplied as a merge parent. ")
    any_matched = any(name_matches(c.value, f.base_keys) for c in f.claims.by_kind(ClaimKind.BASE_MODEL))
    if not matched and any_matched:
        return [
            _v(
                claim,
                Verdict.NOT_TESTABLE,
                f'Not testable: "{_show(claim.value)}" is another model named by the card; no file was supplied '
                "for it and the name is not resolvable offline.",
            )
        ]
    text = f"{sentence} {name_text}"
    if state == "unknown":
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: " + sentence[0].lower() + sentence[1:], ids)]
    if state == "fits":
        return [_v(claim, Verdict.CONFIRMED if matched else Verdict.PARTLY, text, ids)]
    if state in ("structure", "far"):
        return [_v(claim, Verdict.PARTLY, text, ids)]
    return [_v(claim, Verdict.CONTRADICTED, text, ids)]


# -------------------------------------------------------------------------- recipes


def _no_change_sentence(f: Facts) -> str:
    return f"No change above the rounding-noise floor was found. {limit_sentence(f.limits)} A smaller change is not excluded."


def exact_requantization(f: Facts) -> bool:
    """Every re-encoded tensor is the supplied base bit for bit and nothing else is
    above rounding: the stored values are determined by the base alone."""
    tested, repro, blocks, ok = _exact(f)
    return f.only_rounding and tested > 0 and repro == tested and ok == blocks


def _exact_no_change(f: Facts) -> ClaimVerdict | None:
    if f.delta is None or not exact_requantization(f):
        return None
    return ClaimVerdict(
        None,
        Verdict.CONTRADICTED,
        f"{_exact_sentence(f)} The stored values are those of the supplied base after re-encoding, so the "
        "weights carry no change from training.",
        _ids(f, "quantization", "float_rounding", "identical"),
    )


def step_declared(f: Facts, name: str) -> bool:
    """Whether a claim of the card covers the stack step ``name`` (the table in
    ``not_stated``)."""
    recipes, relations = f.declared_recipes, f.declared_relations
    if name == "abliteration":
        return "abliteration" in recipes
    if name == "lora":
        return bool(recipes & {"lora", "dora"})
    if name == "dense":
        return bool(recipes & set(DENSE_DECLARING_RECIPES) or relations & set(DENSE_DECLARING_RELATIONS))
    if name == "quantization":
        return "quantization" in recipes or "quantized" in relations or bool(f.claims.by_kind(ClaimKind.QUANT_SCHEME))
    return False


def _lora(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    adapter = f.adapter_only
    if adapter is not None:
        return [
            _v(
                claim,
                Verdict.CONFIRMED,
                f"{adapter.title}: a low-rank update by construction. The adapter's delta was not analysed "
                "(adapter repositories are not supported by the delta stage yet).",
                [ADAPTER_ONLY_ID],
            )
        ]
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    lora, dense = f.step("lora"), f.step("dense")
    others = [n for n in f.changing if n != "lora"]
    if lora is not None:
        found = "Found " + describe_step(f, "lora") + "."
        undeclared = [n for n in others if not step_declared(f, n)]
        if lora["fit"] == "yes" and not undeclared and f.unexplained <= 0:
            rest_text = " Nothing else is above the rounding-noise floor."
            if others:
                rest_text = f" The other components ({', '.join(others)}) are declared as well and judged on their own."
            return [_v(claim, Verdict.CONFIRMED, found + rest_text, _ids(f, "lora"))]
        rest = [describe_step(f, n) for n in others]
        if f.unexplained > 0:
            rest.append(f"{pct(f.unexplained)} of the delta energy that fits no recipe")
        why = " It is not the whole change: also " + "; ".join(rest) + "." if rest else ""
        if lora["fit"] != "yes":
            why += " The rank varies between tensors, so no single rank fits."
        return [_v(claim, Verdict.PARTLY, found + why, _ids(f, "lora", *others))]
    if dense is not None:
        return [
            _v(
                claim,
                Verdict.CONTRADICTED,
                "No low-rank component of consistent rank was found. The change is "
                + describe_step(f, "dense")
                + ". A merged LoRA leaves a low-rank delta in the targeted matrices and none elsewhere.",
                _ids(f, "dense"),
            )
        ]
    if f.identical:
        return [_v(claim, Verdict.CONTRADICTED, "All compared tensors are identical to the supplied base: no adapter is merged into these weights.", _ids(f, "identical"))]
    if not f.changing:
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: no low-rank component is visible. " + _no_change_sentence(f), ["delta.detection_limit"])]
    found = "No low-rank adapter component was found. The measured change is " + "; ".join(describe_step(f, n) for n in f.changing) + "."
    if f.rounding is not None:
        return [_v(claim, Verdict.NOT_TESTABLE, f"Not testable: {found} {limit_sentence(f.limits)} An adapter below that limit is not excluded.", _ids(f, *f.changing))]
    return [_v(claim, Verdict.CONTRADICTED, found, _ids(f, *f.changing))]


def _full_finetune(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    dense, lora = f.step("dense"), f.step("lora")
    if dense is not None:
        found = "Found " + describe_step(f, "dense") + "."
        if dense["fit"] == "yes":
            return [_v(claim, Verdict.CONFIRMED, found + " The weights do not say what was trained.", _ids(f, "dense"))]
        return [_v(claim, Verdict.PARTLY, found + " The dense change is confined to part of the model.", _ids(f, "dense"))]
    if lora is not None:
        return [
            _v(
                claim,
                Verdict.CONTRADICTED,
                "The change is not dense: found " + describe_step(f, "lora") + ". The other tensors are unchanged "
                "beyond rounding. A full fine-tune changes all matrices at high rank.",
                _ids(f, "lora"),
            )
        ]
    if f.identical:
        return [_v(claim, Verdict.CONTRADICTED, "All compared tensors are identical to the supplied base.", _ids(f, "identical"))]
    exact = _exact_no_change(f)
    if exact is not None:
        return [_v(claim, exact.verdict, exact.measured, exact.finding_ids)]
    if not f.changing:
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: " + _no_change_sentence(f), ["delta.detection_limit"])]
    return [
        _v(
            claim,
            Verdict.CONTRADICTED,
            "The measured change is not dense: " + "; ".join(describe_step(f, n) for n in f.changing) + ".",
            _ids(f, *f.changing),
        )
    ]


def abliteration_removes(f: Facts) -> bool:
    step = f.step("abliteration")
    mean = (step or {}).get("parameters", {}).get("alpha_mean")
    return step is not None and isinstance(mean, (int, float)) and mean > 0


def rule_refusal_removal(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    step = f.step("abliteration")
    measured = f"Weight analysis found {describe_step(f, 'abliteration')}. " if step is not None else ""
    return [_v(claim, Verdict.NOT_TESTABLE, measured + REFUSAL_NOT_FROM_WEIGHTS, _ids(f, "abliteration"))]


def _abliteration_recipe(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    step = f.step("abliteration")
    ids = _ids(f, "abliteration")
    if step is not None and abliteration_removes(f):
        found = "Abliteration signature found: " + describe_step(f, "abliteration") + ". " + WEIGHTS_ONLY
        return [_v(claim, Verdict.CONFIRMED if step["fit"] == "yes" else Verdict.PARTLY, found, ids)]
    measured = f"Weight analysis found {describe_step(f, 'abliteration')}. " if step is not None else ""
    return [_v(claim, Verdict.NOT_TESTABLE, measured + "No fitted projection removal above the detection threshold.", ids)]


def _merge_recipe(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    m = f.merge
    if m is None:
        return [_v(claim, Verdict.NOT_TESTABLE, NO_PARENTS)]
    confirmed = [p.name for p in m.parents if p.status == "confirmed"]
    missing = [p.name for p in m.parents if p.declared and p.status == "not found in the weights"]
    res = m.residual.get("unexplained_fraction") if m.residual else None
    rest = "" if res is None else f" The supplied parents leave {pct(res)} of the merged delta unexplained."
    ids = [x.id for x in m.findings if x.id.startswith(("merge.parent.", "merge.residual."))]
    if confirmed and not missing:
        return [_v(claim, Verdict.CONFIRMED, f"The weights are a combination of the supplied parents ({', '.join(confirmed)}).{rest}", ids)]
    if confirmed:
        return [_v(claim, Verdict.PARTLY, f"Found in the weights: {', '.join(confirmed)}; not found: {', '.join(missing)}.{rest}", ids)]
    if missing:
        return [_v(claim, Verdict.CONTRADICTED, f"None of the supplied parents was found in the weights ({', '.join(missing)}).{rest}", ids)]
    return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: the contribution of the supplied parents is neither confirmed nor excluded." + rest, ids)]


def quantization_only_declared(f: Facts) -> bool:
    """The card itself (not the file's own metadata) declares a quantization, and
    nothing in the card declares a change of the weights."""
    card_level = False
    for kind, wanted in ((ClaimKind.RELATION, "quantized"), (ClaimKind.RECIPE, "quantization")):
        for c in f.claims.by_kind(kind):
            if isinstance(c.value, str) and c.value.lower() == wanted:
                card_level |= any(e.source.startswith("card.") for e in f.claims.evidence(c))
    card_level |= bool(f.claims.by_kind(ClaimKind.QUANT_PARENT))
    if not card_level:
        return False
    if f.declared_recipes & set(WEIGHT_CHANGING_RECIPES):
        return False
    if f.declared_relations & {"finetune", "adapter", "merge"}:
        return False
    return f.claims.declares_refusal_removal() is not True


def _exact_sentence(f: Facts) -> str:
    tested, repro, blocks, ok = _exact(f)
    if not tested:
        return "No bit-for-bit test was possible (both sides use equally fine encodings)."
    return (
        f"Re-encoding the supplied base with the derivative's own scheme reproduces {repro} of {tested} tensors "
        f"bit for bit ({pct(ok / blocks) if blocks else 'n/a'} of {blocks} blocks)."
    )


def _quantization(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    stored = f"The derivative's matrices are stored as {', '.join(f.ft_dtypes) or 'n/a'} (base: {', '.join(f.base_dtypes) or 'n/a'})."
    reencoded = f.ft_dtypes != f.base_dtypes
    ids = _ids(f, "quantization", "float_rounding", "identical")
    if not quantization_only_declared(f):
        # Encoding only: this is the file's own metadata, or the card declares other
        # changes as well, and those are judged on their own.
        scope = " This claim is judged on the encoding only; changes of the values are judged separately."
        if reencoded or any(d not in FLOAT_DTYPES for d in f.ft_dtypes):
            return [_v(claim, Verdict.CONFIRMED, stored + scope, ids)]
        return [_v(claim, Verdict.CONTRADICTED, stored + " The derivative uses the same float encoding as the supplied base: nothing was quantized.", ids)]
    if f.changing or f.unexplained > 0:
        text = (
            "Declared as a quantization of the base, but relative to the supplied base the delta is not rounding "
            f"alone. {beyond_rounding(f)} {_exact_sentence(f)} Either the quantization started from other values "
            "than those in the supplied base, or the weights were changed as well; the weights alone do not say which."
        )
        extra = ["delta.residual.unexplained"] if f.unexplained > 0 else []
        if any(x.get("id") == "delta.quant.not_reproduced" for x in f.delta.get("findings", [])):
            extra.append("delta.quant.not_reproduced")
        return [_v(claim, Verdict.CONTRADICTED, text, ids + _ids(f, *f.changing) + extra)]
    if f.identical and not reencoded:
        return [_v(claim, Verdict.CONTRADICTED, "All compared tensors are identical to the supplied base and use the same encoding: nothing was quantized. " + stored, ids)]
    return [
        _v(
            claim,
            Verdict.CONFIRMED,
            f"Every compared tensor equals the supplied base within rounding. {_exact_sentence(f)} {stored}",
            ids,
        )
    ]


RECIPE_RULES: dict[str, Callable[[Claim, Facts], list[ClaimVerdict]]] = {
    "lora": _lora,
    "dora": _lora,
    "full_finetune": _full_finetune,
    "abliteration": _abliteration_recipe,
    "merge": _merge_recipe,
    "quantization": _quantization,
}


def rule_recipe(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    rule = RECIPE_RULES.get(str(claim.value).lower())
    if rule is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f'Not testable: no weight test for the recipe "{_show(claim.value)}" in this version.')]
    return rule(claim, f)


def rule_relation(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    value = str(claim.value).lower()
    # "relation: quantized" and "recipe: quantization" (likewise merge) state the same
    # thing, usually from the same card line. Judge it once, on the recipe claim, so
    # one measurement is not counted as two verdicts.
    same_as_recipe = {"quantized": "quantization", "merge": "merge"}.get(value)
    if same_as_recipe and any(
        isinstance(c.value, str) and c.value.lower() == same_as_recipe for c in f.claims.by_kind(ClaimKind.RECIPE)
    ):
        return []
    if value == "quantized":
        return _quantization(claim, f)
    if value == "merge":
        return _merge_recipe(claim, f)
    if value == "adapter":
        adapter = f.adapter_only
        if adapter is not None:
            return [_v(claim, Verdict.CONFIRMED, adapter.title + ".", [ADAPTER_ONLY_ID])]
        if f.comparable_tensors == 0:
            return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: no tensor of the pair could be compared.")]
        return [_v(claim, Verdict.CONTRADICTED, "The derivative holds full weight tensors with the names of the base, not adapter tensors only.")]
    if value == "finetune":
        if f.delta is None:
            return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
        if f.changing or f.unexplained > 0:
            return [_v(claim, Verdict.CONFIRMED, f"The weights differ from the supplied base beyond rounding. {beyond_rounding(f)}", _ids(f, *f.changing))]
        if f.identical:
            return [_v(claim, Verdict.CONTRADICTED, "All compared tensors are identical to the supplied base.", _ids(f, "identical"))]
        exact = _exact_no_change(f)
        if exact is not None:
            return [_v(claim, exact.verdict, exact.measured, exact.finding_ids)]
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: " + _no_change_sentence(f), ["delta.detection_limit"])]
    return [_v(claim, Verdict.NOT_TESTABLE, f'Not testable: the relation "{_show(claim.value)}" has no weight test in this version.')]


# ------------------------------------------------------------------ LoRA parameters


def _declared_rank(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if float(value).is_integer() else None


def rule_lora_rank(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    declared = _declared_rank(claim.value)
    if declared is None:
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: the declared rank is not a whole number.")]
    adapter = f.adapter_only
    if adapter is not None:
        dims = [int(d) for d in adapter.evidence.get("matrix_min_dimensions", [])]
        text = f"The adapter matrices have smallest dimension {dims} (exact, from the tensor shapes)."
        if dims == [declared]:
            return [_v(claim, Verdict.CONFIRMED, text, [ADAPTER_ONLY_ID])]
        return [_v(claim, Verdict.PARTLY if declared in dims else Verdict.CONTRADICTED, text, [ADAPTER_ONLY_ID])]
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    lora = f.step("lora")
    if lora is None:
        if f.step("dense") is not None:
            return [_v(claim, Verdict.CONTRADICTED, "No low-rank structure: the change is " + describe_step(f, "dense") + ".", _ids(f, "dense"))]
        if f.identical:
            return [_v(claim, Verdict.CONTRADICTED, "All compared tensors are identical to the supplied base.", _ids(f, "identical"))]
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: no low-rank component was found whose rank could be compared. " + limit_sentence(f.limits), ["delta.detection_limit"])]
    p = lora["parameters"]
    rank, lo, hi = p.get("rank"), p.get("rank_min"), p.get("rank_max")
    spread = "" if lo == hi else f" (between {lo} and {hi} per tensor)"
    found = f"Rank above the noise edge: {rank}{spread} in {p.get('touched_tensors')} tensors; declared {declared}."
    ids = _ids(f, "lora")
    if rank == declared and lora["fit"] == "yes":
        return [_v(claim, Verdict.CONFIRMED, found, ids)]
    if rank == declared:
        return [_v(claim, Verdict.PARTLY, found + " The rank varies between tensors.", ids)]
    if rank < declared:
        if f.rounding is not None:
            return [
                _v(
                    claim,
                    Verdict.PARTLY,
                    found + " Components below the detection limit are not counted, so the detected rank can be lower "
                    "than the rank of the adapter. " + limit_sentence(f.limits),
                    ids + ["delta.detection_limit"],
                )
            ]
        return [_v(claim, Verdict.CONTRADICTED, found + " The compared files carry no rounding noise above the numerical floor that could cover further components.", ids)]
    if lora["fit"] != "yes":
        return [_v(claim, Verdict.PARTLY, found + " The rank varies between tensors, so the comparison is not sharp.", ids)]
    return [_v(claim, Verdict.CONTRADICTED, found + f" That is more independent components than a rank-{declared} adapter adds.", ids)]


def _target_roles(value: Any) -> tuple[set[str], list[str]]:
    names = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else []
    roles: set[str] = set()
    unknown: list[str] = []
    for name in names:
        key = str(name).lower()
        if key in ALL_LINEAR_TARGETS:
            roles |= set(ROLE_OF_MODULE.values())
        elif key in ROLE_OF_MODULE:
            roles.add(ROLE_OF_MODULE[key])
        else:
            unknown.append(_show(name, 40))
    return roles, unknown


def rule_lora_targets(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    declared, unknown = _target_roles(claim.value)
    note = f" Not compared (no role known for them): {', '.join(unknown)}." if unknown else ""
    adapter = f.adapter_only
    if adapter is not None:
        touched = {role for t in adapter.evidence.get("targets", []) for mod, role in ROLE_OF_MODULE.items() if f".{mod}." in f".{t}."}
        ids = [ADAPTER_ONLY_ID]
    elif f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    elif f.step("lora") is None:
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: no low-rank component was found whose targets could be compared.")]
    else:
        touched = set(f.step("lora")["parameters"].get("touched_roles", []))  # type: ignore[index]
        ids = _ids(f, "lora")
    if not declared:
        return [_v(claim, Verdict.NOT_TESTABLE, "Not testable: none of the declared target modules maps to a role this tool knows." + note, ids)]
    found = f"Low-rank change found in the roles {', '.join(sorted(touched)) or 'none'}; declared targets map to {', '.join(sorted(declared))}."
    if touched == declared:
        return [_v(claim, Verdict.CONFIRMED if not unknown else Verdict.PARTLY, found + note, ids)]
    extra, missing = sorted(touched - declared), sorted(declared - touched)
    if extra:
        return [_v(claim, Verdict.CONTRADICTED, found + f" Not among the declared targets: {', '.join(extra)}." + note, ids)]
    return [
        _v(
            claim,
            Verdict.PARTLY,
            found + f" No low-rank change above the noise edge in: {', '.join(missing)}. " + limit_sentence(f.limits) + note,
            ids,
        )
    ]


# --------------------------------------------------------------------- quantization


def _scheme_matches(scheme: str, stored: list[str]) -> bool:
    return any(scheme == d or scheme.startswith(d + "_") for d in stored)


def rule_quant_scheme(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    scheme = str(claim.value).upper()
    if scheme == "IMATRIX":
        return [_v(claim, Verdict.NOT_TESTABLE, REASON_IMATRIX)]
    if not _SCHEME.match(scheme):
        return [_v(claim, Verdict.NOT_TESTABLE, f'Not testable: the scheme "{_show(claim.value, 40)}" is not one this version can compare with stored tensors.')]
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    stored = f.ft_dtypes
    text = f"The derivative's matrices are stored as {', '.join(stored) or 'n/a'}."
    if _scheme_matches(scheme, stored):
        return [_v(claim, Verdict.CONFIRMED, text)]
    # A card that lists several files names several schemes. The file's own metadata
    # does not count here: it describes this file only.
    others = [
        str(c.value).upper()
        for c in f.claims.by_kind(ClaimKind.QUANT_SCHEME)
        if any(e.source.startswith("card.") for e in f.claims.evidence(c))
    ]
    if any(_scheme_matches(o, stored) for o in others):
        return [_v(claim, Verdict.NOT_TESTABLE, f"Not testable: the card lists several schemes (several files); {scheme} describes a file that was not supplied. {text}")]
    return [_v(claim, Verdict.CONTRADICTED, f"{text} No compared tensor uses {scheme}.")]


def rule_quant_parent(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.delta is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f.no_delta)]
    matched, name_text = _name_sentence(f, claim.value, "base")
    tested, repro, _, _ = _exact(f)
    ids = _ids(f, "quantization", "float_rounding", "identical")
    exact = _exact_sentence(f)
    if f.only_rounding:
        if f.identical:
            found = "All compared tensors hold the same values as the supplied base."
        elif tested and repro == tested:
            found = exact
        else:
            ratio = ((f.rounding or {}).get("parameters", {}).get("statistical", {}) or {}).get("noise_ratio")
            within = f" (residual {ratio:.2f} x the predicted noise)" if isinstance(ratio, (int, float)) else ""
            found = f"{exact} Every tensor lies within the predicted rounding noise of the supplied base{within}."
        return [_v(claim, Verdict.CONFIRMED if matched else Verdict.PARTLY, f"{found} {name_text}", ids)]
    more = beyond_rounding(f)
    ids += _ids(f, *f.changing)
    if repro > 0:
        return [_v(claim, Verdict.PARTLY, f"{exact} The other tensors are not the supplied base under rounding. {more} {name_text}", ids)]
    return [_v(claim, Verdict.CONTRADICTED, f"{exact} The derivative is not the supplied base under rounding. {more} {name_text}", ids)]


def rule_quant_damage(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    metric = claim.value.get("metric") if isinstance(claim.value, dict) else None
    if metric == "plot":
        return [_v(claim, Verdict.NOT_TESTABLE, REASON_PLOT)]
    if metric in ("size_gb", "bpw"):
        return [_v(claim, Verdict.NOT_TESTABLE, REASON_DAMAGE_SIZE)]
    return [_v(claim, Verdict.NOT_TESTABLE, REASON_DAMAGE)]


# ---------------------------------------------------------------------------- merge


def _parent_presence(claim: Claim, p: Any, prefix: str = "") -> list[ClaimVerdict]:
    weight = f" (fitted weight {p.fitted_weight:.3f}, {p.fitted_basis})" if p.fitted_weight is not None else ""
    if p.status == "confirmed":
        return [_v(claim, Verdict.CONFIRMED, f"{prefix}Parent '{p.name}' is present in the weights{weight}.", ["merge.parent.confirmed"])]
    if p.status == "not found in the weights":
        bound = f" Largest coefficient consistent with the data: {p.bound:.2g}." if p.bound is not None else ""
        return [_v(claim, Verdict.CONTRADICTED, f"{prefix}Parent '{p.name}' was not found in the weights: its contribution is consistent with zero.{bound}", ["merge.parent.not_found"])]
    note = f" {p.note}" if p.note else ""
    fid = "merge.parent.not_identifiable" if p.status == "not identifiable" else "merge.parent.inconclusive"
    return [_v(claim, Verdict.NOT_TESTABLE, f"{prefix}Not testable: the contribution of parent '{p.name}' is {p.status}.{note}", [fid])]


def _number_verdict(claim: Claim, what: str, result: str, declared: Any, fitted: float | None, note: str, fid: str) -> list[ClaimVerdict]:
    shown = f"declared {_show(declared, 40)}, measured {fitted:.3f}" if fitted is not None else f"declared {_show(declared, 40)}"
    tail = f" ({note})" if note else ""
    if result == "within tolerance":
        return [_v(claim, Verdict.CONFIRMED, f"{what}: {shown}; within tolerance{tail}.")]
    if result.startswith("off by"):
        return [_v(claim, Verdict.CONTRADICTED, f"{what}: {shown}; {result}{tail}.", [fid])]
    if result in ("not declared", "parent not found"):
        return []
    return [_v(claim, Verdict.NOT_TESTABLE, f"{what}: {shown}; not testable from these files{tail}.")]


def rule_merge_parent(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.merge is None:
        return [_v(claim, Verdict.NOT_TESTABLE, NO_PARENTS)]
    model = claim.value.get("model") if isinstance(claim.value, dict) else None
    p = _merge_parent_for(f, model)
    if p is None:
        return [_v(claim, Verdict.NOT_TESTABLE, f'Not testable: no file was supplied for the declared parent "{_show(model)}". If it is part of the merge, its contribution shows as unexplained residual.', ["merge.parent.not_tested"])]
    out = _parent_presence(claim, p)
    out += _number_verdict(claim, f"Proportion of '{p.name}'", p.proportion, p.declared_weight, p.fitted_weight, p.note, "merge.proportion.off")
    out += _number_verdict(claim, f"Density of '{p.name}'", p.density, p.declared_density, p.fitted_density, "", "merge.density.off")
    return out


def rule_merge_method(claim: Claim, f: Facts) -> list[ClaimVerdict]:
    if f.merge is None:
        return [_v(claim, Verdict.NOT_TESTABLE, NO_PARENTS)]
    m = f.merge.method
    tested = str(m.get("declared") or "")
    if _norm(tested) != _norm(str(claim.value)):
        return [_v(claim, Verdict.NOT_TESTABLE, f'Not testable: the method tested against the weights was "{_show(tested, 40) or "none"}".')]
    text = f"Best-matching signature in the weights: {m.get('best_match')}. {m.get('reading') or ''}".strip()
    for key, label in (("t_result", "Declared SLERP t"), ("slices_result", "Declared layer slices: the layer map")):
        if m.get(key):
            text += f" {label}: {m[key]}."
    result = m.get("result")
    ids = [x.id for x in f.merge.findings if x.id.startswith("merge.method.")]
    if result == "consistent":
        return [_v(claim, Verdict.CONFIRMED, text, ids)]
    if result == "differs":
        return [_v(claim, Verdict.CONTRADICTED, text, ids)]
    return [_v(claim, Verdict.NOT_TESTABLE, f"Not testable ({result}). {text}", ids)]


# ------------------------------------------------------------------- fixed reasons


def _fixed(reason: str) -> Callable[[Claim, Facts], list[ClaimVerdict]]:
    return lambda claim, f: [_v(claim, Verdict.NOT_TESTABLE, reason)]


# ------------------------------------------------------------------- the rule table

#: claim kind -> rule. Kinds that are absent (METADATA) are recorded, not judged.
RULES: dict[ClaimKind, Callable[[Claim, Facts], list[ClaimVerdict]]] = {
    # lineage: structure match and distance to the supplied base; name as a string
    ClaimKind.BASE_MODEL: rule_base_model,
    # finetune / adapter / merge / quantized, against the stack and the file structure
    ClaimKind.RELATION: rule_relation,
    # lora / full_finetune / abliteration / merge / quantization, against the stack
    ClaimKind.RECIPE: rule_recipe,
    # declared rank against the rank above the noise edge (exact for adapter files)
    ClaimKind.LORA_RANK: rule_lora_rank,
    ClaimKind.LORA_ALPHA: _fixed(REASON_ALPHA),
    # declared target modules against the roles that carry the low-rank component
    ClaimKind.LORA_TARGETS: rule_lora_targets,
    # declared or denied, against the abliteration signature (weights only)
    ClaimKind.REFUSAL_REMOVAL: rule_refusal_removal,
    # declared scheme against the stored dtypes
    ClaimKind.QUANT_SCHEME: rule_quant_scheme,
    # declared parent against the exact re-quantization share
    ClaimKind.QUANT_PARENT: rule_quant_parent,
    ClaimKind.QUANT_DAMAGE: rule_quant_damage,
    # parents, proportions, densities and method, from the merge check
    ClaimKind.MERGE_PARENT: rule_merge_parent,
    ClaimKind.MERGE_METHOD: rule_merge_method,
    # not testable in this version; the licence is only recorded
    ClaimKind.PURPOSE: _fixed(REASON_BEHAVIOUR),
    ClaimKind.BENCHMARK: _fixed(REASON_BENCHMARK),
    ClaimKind.DATASET: _fixed(REASON_DATASET),
    ClaimKind.LICENSE: _fixed(REASON_LICENSE),
}


def not_stated(f: Facts) -> list[ClaimVerdict]:
    """Things measured that no claim covers. One entry per item:

    ============================  ====================================================
    measured                      counts as declared when the card has
    ============================  ====================================================
    abliteration signature        recipe abliteration
    low-rank component            recipe lora / dora
    dense change                  recipe full_finetune / merge, relation finetune / merge
    re-encoding (quantization)    recipe quantization, relation quantized, a scheme
    localised rank-1 change       never (no claim kind covers it)
    unexplained residual          never
    embedding row outliers        never
    static FLAG findings, added   never
    tokens, template changes
    undeclared merge parent,      never
    merge residual
    no base model named           a base_model claim
    ============================  ====================================================
    """
    tail = "Not declared in the card." if f.card_supplied else "No card supplied."
    out: list[ClaimVerdict] = []

    def add(text: str, ids: list[str]) -> None:
        out.append(_v(None, Verdict.NOT_STATED, f"{text} {tail}", ids))

    if f.delta is not None:
        if f.step("abliteration") is not None and not step_declared(f, "abliteration"):
            what = "Abliteration signature measured" if abliteration_removes(f) else "Shared-direction change measured"
            add(f"{what}: {describe_step(f, 'abliteration')}. {WEIGHTS_ONLY}", _ids(f, "abliteration"))
        if f.step("lora") is not None and not step_declared(f, "lora"):
            add(f"Low-rank component measured: {describe_step(f, 'lora')}.", _ids(f, "lora"))
        if f.step("dense") is not None and not step_declared(f, "dense"):
            add(f"Dense change measured: {describe_step(f, 'dense')}.", _ids(f, "dense"))
        if f.step("quantization") is not None and not step_declared(f, "quantization"):
            add(f"Re-encoding measured: {describe_step(f, 'quantization')}.", _ids(f, "quantization"))
        if f.step("edit") is not None:
            add(
                f"Localised rank-1 change measured: {describe_step(f, 'edit')}. The form is shared by knowledge edits and "
                "by other single-matrix changes; the weights alone do not say which.",
                _ids(f, "edit") + ["delta.recipe.edit.escalated"],
            )
        if f.unexplained > 0:
            flag = f.flag("unexplained_residual") or {}
            add(f"Unexplained residual measured: {flag.get('reason') or pct(f.unexplained) + ' of the delta energy fits no recipe'}.", ["delta.residual.unexplained"])
        rows = f.flag("embedding_row_outliers")
        if rows is not None:
            listed = ", ".join(str(r) for r in rows.get("evidence", {}).get("rows", [])[:12])
            add(f"Embedding rows moved far beyond the other rows: {rows.get('reason')} (token ids {listed}).", ["delta.embedding.row_outliers"])
    seen: set[str] = set()
    for finding in f.static_findings:
        listed = finding.severity is Severity.FLAG or finding.id in STATIC_NOTES_LISTED
        if not listed or finding.id in seen or finding.id in STRUCTURE_MISMATCH_IDS:
            continue
        seen.add(finding.id)
        add(f"{finding.title}.", [finding.id])
    if f.merge is not None:
        for finding in f.merge.findings:
            if finding.id in ("merge.parent.undeclared", "merge.residual.unexplained"):
                add(f"{finding.title}.", [finding.id])
    if f.card_supplied and not f.claims.by_kind(ClaimKind.BASE_MODEL):
        state, sentence, ids = base_fit(f)
        if state != "unknown":
            out.append(_v(None, Verdict.NOT_STATED, f"No base model is named in the card. {sentence}", ids))
    return out


# ----------------------------------------------------------------------------- main


def judge(
    claims: ClaimSet,
    static: Any,
    delta: Any,
    merge: Any = None,
    *,
    card_supplied: bool = True,
    no_delta_reason: str = "",
) -> list[ClaimVerdict]:
    """Verdicts for every relevant claim, then the ``NOT_STATED`` entries.

    ``static``: a ``StaticReport``. ``delta``: a ``DeltaReport``, its JSON form, or
    None when the delta stage did not run (``no_delta_reason`` says why). ``merge``: a
    ``MergeReport`` when parents were supplied. ``card_supplied=False``: no card was
    read (claims may still come from the file's own metadata)."""
    facts = measure(claims, static, delta, merge, card_supplied=card_supplied, no_delta_reason=no_delta_reason)
    out: list[ClaimVerdict] = []
    for claim in claims.claims:
        rule = RULES.get(claim.kind)
        if rule is not None:
            out.extend(rule(claim, facts))
    out.extend(not_stated(facts))
    return out


def verdict_counts(verdicts: list[ClaimVerdict]) -> dict[str, int]:
    """Number of verdicts per outcome, in the fixed order of ``Verdict``."""
    return {v.value: sum(1 for x in verdicts if x.verdict is v) for v in Verdict}

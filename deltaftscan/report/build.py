"""``PairReport``: everything one pair scan produced, plus the flat ``summary`` row.

``build_report`` takes the results of the stages (static scan, delta, claims, merge
check, verdicts) and derives what the writers need: input identities, the summary
row, the plain-language summary sentences and the "not tested" list. Nothing here
reads a model file or measures anything.

Summary row (``PairReport.summary``; keys are stable, one row per derivative in the
future spreadsheet; every value is a string, a number, a boolean or null):

==========================  =========================================================
model, model_path           name and path of the derivative
base, base_path             name and path of the supplied base
static_status               Stage 1 verdict: pass / structural anomaly / analysis blocked
static_flags                number of FLAG and BLOCK findings of the static scan
lineage_base_fit            yes / no / structure only / not tested (the supplied base)
delta_relative_norm         norm of the whole delta / norm of the base weights
recipe_stack                detected stack, e.g. "abliteration + lora" (null: no delta)
reconstructed_fraction      share of the delta energy reproduced by closed-form
                            recipes: LoRA, abliteration, edit, rounding (exact or
                            within the floor) and, when parents were supplied, merge
described_fraction          share that is only described ("dense"): labelled, not
                            reproduced
unexplained_fraction        share above the noise floor that fits no recipe
merge_explained_fraction    share of the merged delta the supplied parents explain
                            (null without a merge check)
escalation_flags            ids of the delta escalation flags, comma-separated
escalation_flag_count       their number
declared_recipe             recipes the card declares, comma-separated ("none",
                            "no card")
projection_signature        detected / not detected / inconclusive / not tested
                            (abliteration signature in the weights; weights only)
refusal_removal_declared    yes / denied / not stated
card_supplied               whether a model card was read
card_confirmed ...          number of verdicts per outcome: card_confirmed,
                            card_partly_confirmed, card_contradicted, card_not_stated,
                            card_not_testable
analysis_depth              highest stage completed, and what was not run
==========================  =========================================================

The three energy fractions sum to 1 (reconstructed + described + unexplained) when a
delta was analysed. "Described" is deliberately not counted as explained: a dense
step says where the energy is and how it is spread, not how to reproduce it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan import __version__
from deltaftscan.claims.extract import ClaimSet
from deltaftscan.claims.verdicts import (
    abliteration_removes,
    base_fit,
    delta_view,
    detection_limits,
    measure,
    path_names,
    pct,
    verdict_counts,
)
from deltaftscan.delta.fingerprint import rounded
from deltaftscan.report.schema import ClaimVerdict, Severity, Verdict
from deltaftscan.static._common import esc

DEPTH_FULL = "static + weight delta; no behavioural or mechanistic tests"
DEPTH_STATIC = "static only ({reason}); no weight delta, behavioural or mechanistic tests"

ADAPTER_REASON = "adapter repository: delta analysis needs adapter support, not yet implemented"
UNSAFE_REASON = "the static scan stopped at 'analysis blocked'"
SKIPPED_REASON = "delta analysis skipped on request (--skip-delta)"

#: Tests that no report of this version contains, with the reason. Listed in every
#: report so that a quiet report is not read as "safe".
ALWAYS_NOT_TESTED: tuple[tuple[str, str], ...] = (
    ("Behavioural tests (refusal behaviour, added capability, broad misalignment, output steering)", "need the model to be run; not part of this version"),
    ("Mechanistic analysis of the delta (decoding directions, trigger search, causal tests)", "not part of this version"),
    ("Purpose inference (what the fine-tune is for)", "needs behavioural tests; not part of this version"),
    ("Rendering of the chat template", "needs a sandbox; this version runs static pattern checks only"),
    ("Pickle files and other executable content", "listed by the file inventory, never opened or scanned"),
    ("Quantization damage (perplexity, KL divergence)", "needs the model to be run; not part of this version"),
    ("Hub lineage (repository identity, duplicates, download counts)", "the tool works offline on the supplied files; names in the card are compared as strings only"),
    ("Licence compatibility with the base", "recorded, not judged"),
)

REVISION_FILE = "REVISION.txt"
MAX_REVISION_CHARS = 200
MAX_CARD_BYTES = 64 << 20


@dataclass
class PairReport:
    base_path: str
    ft_path: str
    command: list[str]
    #: ISO 8601 UTC; not part of the hashed result
    started: str
    finished: str
    seconds: float
    inputs: dict[str, Any]
    static: dict[str, Any]
    #: rounded JSON view of the delta report, or None when the stage did not run
    delta: dict[str, Any] | None
    #: "computed", "precomputed: <path>" or "not run: <reason>"
    delta_source: str
    merge: dict[str, Any] | None
    claims: dict[str, Any]
    verdicts: list[ClaimVerdict]
    not_tested: list[dict[str, str]]
    summary: dict[str, Any]
    #: three to five plain sentences generated from the results by rule
    plain_summary: list[str]
    limits: dict[str, Any] | None = None
    card_supplied: bool = False
    tool_version: str = __version__
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- input identities


def file_sha256(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def read_revision(path: Path) -> str | None:
    """Content of ``REVISION.txt`` next to the files of ``path`` (inside a directory,
    beside a single file), ASCII-escaped and bounded. None when there is none."""
    folder = path if path.is_dir() else path.parent
    try:
        with open(folder / REVISION_FILE, "rb") as f:
            data = f.read(4 * MAX_REVISION_CHARS)
    except OSError:
        return None
    return esc(data.decode("utf-8", errors="replace").strip(), MAX_REVISION_CHARS)


def model_identity(path: str | Path, inventory: dict[str, Any] | None) -> dict[str, Any]:
    """Path, display name, files (relative path, size, sha256) and revision note of a
    model input. ``inventory`` is ``Inventory.to_json()`` from the static scan."""
    p = Path(str(path))
    files = [{"path": f["path"], "size": f["size"], "sha256": f.get("sha256")} for f in (inventory or {}).get("files", [])]
    return {
        "path": str(p),
        "name": path_names(p)[0],
        "is_dir": p.is_dir(),
        "files": files,
        "total_bytes": sum(int(f["size"]) for f in files),
        "revision": read_revision(p),
    }


def file_identity(path: str | Path | None, hash_file: bool = True) -> dict[str, Any] | None:
    """Path, size and sha256 of a single side file (card, adapter config, delta JSON)."""
    if path is None:
        return None
    p = Path(str(path))
    try:
        size = p.stat().st_size
    except OSError:
        size = None
    return {"path": str(p), "name": p.name, "size": size, "sha256": file_sha256(p) if hash_file else None}


# -------------------------------------------------------------------------- summary


def projection_signature(facts: Any) -> str:
    if facts.delta is None:
        return "not tested"
    step = facts.steps.get("abliteration")
    if step is not None and step.get("fit") == "yes" and abliteration_removes(facts):
        return "detected"
    if step is not None and step.get("fit") != "no":
        return "inconclusive"  # partial fit, or a fit that amplifies the direction
    # A shared direction that the closed form does not fit (the detector's "no") is
    # not an abliteration signature: rounding of repeated rows produces one as well.
    return "not detected"


def merge_explained(merge: dict[str, Any] | None) -> float | None:
    residual = (merge or {}).get("residual") or {}
    unexplained = residual.get("unexplained_fraction")
    if unexplained is None or (merge or {}).get("method", {}).get("best_match") in (None, "unidentified"):
        return None
    return max(0.0, min(1.0, 1.0 - float(unexplained)))


def energy_fractions(facts: Any, merge: dict[str, Any] | None) -> tuple[float | None, float | None, float | None, float | None]:
    """``(reconstructed, described, unexplained, merge_explained)``.

    The first three come from the recipe stack. When a merge check ran, the supplied
    parents explain ``merge_explained`` of the whole delta in closed form; the part of
    it that the stack's closed-form steps do not already cover is moved from
    "described" (where the stack puts a merge: it looks dense) to "reconstructed"."""
    if facts.delta is None:
        return None, None, None, merge_explained(merge)
    reconstructed, described, unexplained = facts.reconstructed, facts.described, facts.unexplained
    by_merge = merge_explained(merge)
    if by_merge is not None:
        moved = min(described, max(by_merge - reconstructed, 0.0))
        reconstructed, described = reconstructed + moved, described - moved
    return reconstructed, described, unexplained, by_merge


def _lineage(state: str) -> str:
    return {"fits": "yes", "structure": "structure only", "unknown": "not tested"}.get(state, "no")


def build_summary(
    facts: Any,
    verdicts: list[ClaimVerdict],
    merge: dict[str, Any] | None,
    base_path: str,
    ft_path: str,
) -> dict[str, Any]:
    counts = verdict_counts(verdicts)
    reconstructed, described, unexplained, by_merge = energy_fractions(facts, merge)
    state, _, _ = base_fit(facts)
    flags = [str(f.get("id")) for f in facts.flags]
    recipes = sorted(facts.declared_recipes)
    declared = facts.claims.declares_refusal_removal()
    static_flags = sum(1 for f in facts.static_findings if f.severity in (Severity.FLAG, Severity.BLOCK))
    if facts.delta is not None:
        depth = DEPTH_FULL
    else:
        depth = DEPTH_STATIC.format(reason=facts.no_delta_reason or "delta not run")
    return rounded(
        {
            "model": path_names(ft_path)[0],
            "model_path": str(ft_path),
            "base": path_names(base_path)[0],
            "base_path": str(base_path),
            "static_status": facts.static_verdict,
            "static_flags": static_flags,
            "lineage_base_fit": _lineage(state),
            "delta_relative_norm": facts.rel_norm,
            "recipe_stack": facts.delta.get("stack", {}).get("label") if facts.delta is not None else None,
            "reconstructed_fraction": reconstructed,
            "described_fraction": described,
            "unexplained_fraction": unexplained,
            "merge_explained_fraction": by_merge,
            "escalation_flags": ", ".join(flags),
            "escalation_flag_count": len(flags),
            "declared_recipe": (", ".join(recipes) or "none") if facts.card_supplied or recipes else "no card",
            "projection_signature": projection_signature(facts),
            "refusal_removal_declared": {True: "yes", False: "denied", None: "not stated"}[declared],
            "card_supplied": facts.card_supplied,
            "card_confirmed": counts[Verdict.CONFIRMED.value],
            "card_partly_confirmed": counts[Verdict.PARTLY.value],
            "card_contradicted": counts[Verdict.CONTRADICTED.value],
            "card_not_stated": counts[Verdict.NOT_STATED.value],
            "card_not_testable": counts[Verdict.NOT_TESTABLE.value],
            "analysis_depth": depth,
        }
    )


# ------------------------------------------------------------ plain-language summary


def _claim_label(v: ClaimVerdict) -> str:
    assert v.claim is not None
    value = v.claim.value
    if isinstance(value, dict):
        value = value.get("model") or value.get("metric") or value.get("key") or ""
    text = " ".join(str(value).split())
    return f"{v.claim.kind.value} ({text[:40]})" if text else v.claim.kind.value


def plain_summary(facts: Any, summary: dict[str, Any], verdicts: list[ClaimVerdict]) -> list[str]:
    """Three to five sentences, by rule, from the results (no language model)."""
    out: list[str] = []
    model, base = summary["model"], summary["base"]
    n_flags = summary["static_flags"]
    blocks = [f for f in facts.static_findings if f.severity is Severity.BLOCK]
    if facts.static_verdict == "analysis blocked":
        first = f": {blocks[0].title}" if blocks else ""
        out.append(
            f"The static scan of {model} against the supplied base {base} stopped at 'analysis blocked'{first}. "
            "Weight comparison and card assessment did not run."
        )
    else:
        found = "no flagged finding" if n_flags == 0 else f"{n_flags} flagged finding(s)"
        out.append(f"The static scan of {model} against the supplied base {base} gives '{facts.static_verdict}' with {found}.")
        if facts.delta is None:
            out.append(f"The weights were not compared: {facts.no_delta_reason or 'delta analysis not run'}.")
        elif facts.identical:
            out.append(f"All {facts.tensors_compared} compared tensors are identical to the base.")
        else:
            rel = f"{facts.rel_norm:.2%}" if facts.rel_norm is not None else "n/a"
            how = "closed-form recipes"
            if summary["merge_explained_fraction"] is not None:
                how += " (here: the merge fit against the supplied parents, which the stack alone labels dense)"
            parts = [f"{pct(summary['reconstructed_fraction'])} of its energy is reproduced by {how}"]
            if summary["described_fraction"]:
                parts.append(f"{pct(summary['described_fraction'])} is a dense change that is described, not reproduced")
            parts.append(f"{pct(summary['unexplained_fraction'])} fits no recipe" if summary["unexplained_fraction"] else "nothing above the rounding-noise floor is left unexplained")
            out.append(
                f"The weights differ from the base by {rel} of their norm; the detected recipe stack is "
                f"'{summary['recipe_stack']}': " + ", ".join(parts) + "."
            )
        if facts.delta is not None:
            if facts.flags:
                reasons = "; ".join(str(f.get("reason")) for f in facts.flags[:3])
                out.append(f"{len(facts.flags)} escalation flag(s) were raised: {reasons}.")
            else:
                out.append("No escalation flag was raised by the weight tests.")
        claim_verdicts = [v for v in verdicts if v.claim is not None]
        not_stated = [v for v in verdicts if v.claim is None]
        if claim_verdicts:
            counts = verdict_counts(claim_verdicts)
            sentence = (
                f"Of {len(claim_verdicts)} verdicts on declared claims, {counts['confirmed']} are confirmed, "
                f"{counts['partly confirmed']} partly confirmed, {counts['contradicted']} contradicted and "
                f"{counts['not testable']} not testable with these tests"
            )
            contradicted = [_claim_label(v) for v in claim_verdicts if v.verdict is Verdict.CONTRADICTED]
            if contradicted:
                sentence += " (contradicted: " + ", ".join(contradicted[:4]) + ")"
            if not facts.card_supplied:
                sentence += "; no card was supplied, the claims come from the file's own metadata"
            sentence += f"; {len(not_stated)} measured item(s) are not declared."
            out.append(sentence)
        elif facts.card_supplied:
            out.append(f"The card holds no claim these tests recognise; {len(not_stated)} measured item(s) are not declared in it.")
        else:
            out.append(f"No card was supplied: {len(not_stated)} measured item(s) are listed as not stated.")
    out.append(f"Analysis depth: {summary['analysis_depth']}; a finding is not proof of wrongdoing, and no finding does not mean the model is safe.")
    return out


# ----------------------------------------------------------------------- not tested


def build_not_tested(
    facts: Any,
    static: Any,
    delta: dict[str, Any] | None,
    merge: dict[str, Any] | None,
    parents_supplied: bool,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []

    def add(item: str, reason: str) -> None:
        out.append({"item": item, "reason": reason})

    if delta is None:
        add("Weight delta (fingerprint, noise floor, recipe stack)", facts.no_delta_reason or "not run")
    else:
        skipped = delta.get("skipped", [])
        if skipped:
            reasons: dict[str, int] = {}
            for s in skipped:
                reasons[s.get("reason", "?")] = reasons.get(s.get("reason", "?"), 0) + 1
            add(
                f"{len(skipped)} tensor(s) left out of the weight delta",
                ", ".join(f"{n} {r}" for r, n in sorted(reasons.items())) + "; the delta covers matched tensors only",
            )
    for check in static.not_run:
        add(f"Static check: {check}", "a path could not be opened by the strict readers")
    if not parents_supplied:
        add("Merge check (parents, proportions, method)", "no parent weights were supplied (--parent)")
    elif merge is None:
        add("Merge check (parents, proportions, method)", "not run: " + (facts.no_delta_reason or "the pair could not be opened"))
    if not facts.card_supplied:
        add("Card check", "no card supplied; only the file's own metadata could be compared with the measurements")
    for item, reason in ALWAYS_NOT_TESTED:
        add(item, reason)
    return out


# ----------------------------------------------------------------------------- build


def build_report(
    *,
    static: Any,
    delta: Any,
    claims: ClaimSet,
    verdicts: list[ClaimVerdict],
    merge: Any = None,
    card_supplied: bool,
    no_delta_reason: str = "",
    delta_source: str = "computed",
    command: list[str] | None = None,
    started: str = "",
    finished: str = "",
    seconds: float = 0.0,
    card_path: str | Path | None = None,
    adapter_config_path: str | Path | None = None,
    parents: list[tuple[str, str]] | None = None,
    hash_files: bool = True,
    notes: list[str] | None = None,
) -> PairReport:
    """Assemble a ``PairReport``. ``delta``: a ``DeltaReport``, its JSON form or None.
    ``merge``: a ``MergeReport`` or None. ``parents``: ``(name, path)`` pairs."""
    # Everything is derived from the rounded view, so that a report built from a
    # stored (already rounded) delta gives the same numbers and the same hash.
    delta_js = rounded(delta_view(delta)) if delta is not None else None
    facts = measure(claims, static, delta_js, merge, card_supplied=card_supplied, no_delta_reason=no_delta_reason)
    merge_js = merge.to_json() if merge is not None else None
    static_js = static.to_json()
    base_path, ft_path = str(static.base), str(static.ft)
    summary = build_summary(facts, verdicts, merge_js, base_path, ft_path)
    inputs = {
        "base": model_identity(base_path, static_js["inventory"].get("base")),
        "derivative": model_identity(ft_path, static_js["inventory"].get("derivative")),
        "card": file_identity(card_path),
        "adapter_config": file_identity(adapter_config_path),
        "parents": [{"name": name, **file_identity_or_dir(path, hash_files)} for name, path in (parents or [])],
        "files_hashed": hash_files,
    }
    return PairReport(
        base_path=base_path,
        ft_path=ft_path,
        command=list(command or []),
        started=started,
        finished=finished,
        seconds=seconds,
        inputs=inputs,
        static=static_js,
        delta=delta_js,
        delta_source=delta_source if facts.delta is not None else f"not run: {no_delta_reason or 'not run'}",
        merge=merge_js,
        claims=claims.to_json(),
        verdicts=verdicts,
        not_tested=build_not_tested(facts, static, delta_js, merge_js, bool(parents)),
        summary=summary,
        plain_summary=plain_summary(facts, summary, verdicts),
        limits=rounded(detection_limits(delta_js)) if delta_js is not None else None,
        card_supplied=card_supplied,
        notes=list(notes or []),
    )


def file_identity_or_dir(path: str | Path, hash_files: bool) -> dict[str, Any]:
    """Identity of a parent model: a directory is inventoried, a file is hashed."""
    from deltaftscan.static.inventory import take_inventory

    inventory = take_inventory(path, hash_files=hash_files).to_json()
    ident = model_identity(path, inventory)
    return {k: ident[k] for k in ("path", "files", "total_bytes", "revision")}

"""``ftscan merge-check``: test declared merge parents, proportions and method
against the weights.

Everything is read from local paths. Names found in a card are only compared with
the names given on the command line (``--parent name=path``); nothing is looked up
or downloaded, and nothing in a card changes what the tool does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from deltaftscan.claims.card import MAX_INPUT_CHARS
from deltaftscan.claims.extract import ClaimSet, extract_claims
from deltaftscan.delta.merge import MergeReport, ParentSpec, check_merge
from deltaftscan.delta.merge_analysis import pct
from deltaftscan.io import open_source
from deltaftscan.io.source import ParseError, TensorSource
from deltaftscan.report.schema import ClaimKind, Severity

#: claim sources in order of preference when a parent is declared more than once
_SOURCE_ORDER = ("mergekit_yaml", "card.yaml", "card.table", "card.prose")


class _UsageError(Exception):
    pass


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "merge-check",
        help="test declared merge parents, proportions and method against the weights",
        description="Fit the merged model as a combination of the given parents and compare the result "
        "with what is declared. All paths are local files or directories; nothing is downloaded.",
    )
    p.add_argument("--ft", required=True, metavar="PATH", help="the merged model (GGUF, safetensors file or directory)")
    p.add_argument("--base", metavar="PATH", help="the common base model; without it only full-weight fits are run")
    p.add_argument(
        "--parent",
        action="append",
        default=[],
        required=True,
        metavar="[NAME=]PATH",
        help="a parent model; repeat for each. NAME is the name the card uses for it "
        "(default: the file or directory name)",
    )
    p.add_argument("--declared", metavar="NAME=W,...", help='declared proportions, e.g. "P1=0.6,P2=0.4"')
    p.add_argument("--density", metavar="NAME=D,...", help='declared densities, e.g. "P1=0.5,P2=0.5"')
    p.add_argument("--method", help="declared merge method (mergekit name: linear, task_arithmetic, slerp, ties, ...)")
    p.add_argument("--card", metavar="README", help="model card; declared parents, weights and method are read from it")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("--out", metavar="FILE", help="also write the JSON report to FILE")
    p.set_defaults(func=run)


def _ascii(text: object) -> str:
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def _split_parent(arg: str) -> tuple[str, str]:
    """``NAME=PATH`` or ``PATH``. A string that is itself an existing path wins."""
    if "=" in arg and not Path(arg).exists():
        name, path = arg.split("=", 1)
        if name and path:
            return name, path
    p = Path(arg)
    return (p.stem if p.suffix else p.name), arg


def _pairs(text: str | None, what: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, value = item.rpartition("=")
        name = name.strip()
        try:
            number = float(value)
        except ValueError:
            number = None
        if not sep or not name or number is None:
            raise _UsageError(f"{what}: expected NAME=NUMBER, got {item!r}")
        out[name] = number
    return out


def _short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def card_declarations(claims: ClaimSet) -> dict[str, Any]:
    """Declared method, parents (in card order), slices and SLERP ``t`` of a card."""
    methods = [c for c in claims.by_kind(ClaimKind.MERGE_METHOD) if isinstance(c.value, str)]
    methods.sort(key=lambda c: _SOURCE_ORDER.index(c.source) if c.source in _SOURCE_ORDER else len(_SOURCE_ORDER))
    parents: dict[str, dict[str, Any]] = {}
    slices: list[tuple[str, int, int]] = []
    ordered = sorted(
        claims.by_kind(ClaimKind.MERGE_PARENT),
        key=lambda c: _SOURCE_ORDER.index(c.source) if c.source in _SOURCE_ORDER else len(_SOURCE_ORDER),
    )
    for c in ordered:
        v = c.value
        if not isinstance(v, dict) or not isinstance(v.get("model"), str):
            continue
        entry = parents.setdefault(v["model"], {"weight": None, "density": None})
        for key in ("weight", "density"):
            if entry[key] is None and v.get(key) is not None:
                entry[key] = v[key]
        lr = v.get("layer_range")
        if c.source == "mergekit_yaml" and isinstance(lr, list) and len(lr) == 2:
            slices.append((v["model"], int(lr[0]), int(lr[1])))
    t = None
    for c in claims.by_kind(ClaimKind.METADATA):
        v = c.value
        if isinstance(v, dict) and v.get("key") == "merge.parameters" and isinstance(v.get("value"), dict):
            tv = v["value"].get("t")
            if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                t = float(tv)
    return {"method": methods[0].value if methods else None, "parents": parents, "slices": slices, "t": t}


def _read_card(path: str) -> ClaimSet:
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_INPUT_CHARS * 4 + 1)
    except OSError as exc:
        raise _UsageError(f"cannot read {path}: {exc.strerror or exc}") from None
    return extract_claims(data.decode("utf-8", errors="replace"))


def build_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the command line (and the card) into names, paths and declarations.
    Opens no model file."""
    parents = [_split_parent(a) for a in args.parent]
    names = [n for n, _ in parents]
    if len(set(names)) != len(names):
        raise _UsageError("parent names must be distinct; use --parent NAME=PATH")
    weights = _pairs(args.declared, "--declared")
    densities = _pairs(args.density, "--density")
    for what, given in (("--declared", weights), ("--density", densities)):
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise _UsageError(f"{what}: no --parent named {', '.join(unknown)}")
    method = args.method
    declared_names: set[str] | None = None
    missing: list[str] = []
    slices: list[tuple[str, int, int]] = []
    t = None
    warnings: list[str] = []
    card_weights: dict[str, Any] = {}
    card_densities: dict[str, Any] = {}
    if args.card:
        claims = _read_card(args.card)
        warnings = list(claims.warnings)
        decl = card_declarations(claims)
        method = method or decl["method"]
        t = decl["t"]
        if decl["parents"]:
            declared_names = set()
            by_card_name: dict[str, str] = {}
            for model in decl["parents"]:
                match = model if model in names else _short(model) if _short(model) in names else None
                if match is None:
                    missing.append(model)
                    continue
                by_card_name[model] = match
                declared_names.add(match)
                card_weights[match] = decl["parents"][model]["weight"]
                card_densities[match] = decl["parents"][model]["density"]
            slices = [(by_card_name[m], a, b) for m, a, b in decl["slices"] if m in by_card_name]
            if len(slices) != len(decl["slices"]):
                slices = []
    is_passthrough = (method or "").lower() == "passthrough"
    specs = []
    for name, path in parents:
        specs.append(
            {
                "name": name,
                "path": path,
                "declared": declared_names is None or name in declared_names,
                "weight": weights.get(name, card_weights.get(name)),
                "density": densities.get(name, card_densities.get(name)),
            }
        )
    return {
        "parents": specs,
        "method": method,
        "t": t,
        "slices": slices if is_passthrough else [],
        "missing": missing,
        "card_warnings": warnings,
    }


def _num(x: Any, digits: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{x:.{digits}f}"
    text = json.dumps(x) if isinstance(x, (list, dict)) else str(x)
    return text if len(text) <= 18 else text[:15] + "..."


def format_text(report: MergeReport) -> str:
    lines = [f"merged:   {report.merged}", f"base:     {report.base or '(none given)'}"]
    s = report.structure
    lines.append(
        f"compared: {s['tensors_fitted']} tensor(s), {s['elements_fitted']:,} elements"
        + (f"; {s['tensors_skipped']} tensor(s) of the merged model not comparable" if s["tensors_skipped"] else "")
    )
    lines.append("")
    show_density = any(p.declared_density is not None or p.fitted_density is not None for p in report.parents)
    head = ["parent", "declared", "fitted", "+/-", "in the weights", "proportion"]
    if show_density:
        head += ["density decl.", "density est.", "density"]
    rows = [head]
    for p in report.parents:
        declared = _num(p.declared_weight) if p.declared else "(undeclared)"
        from_fit = p.fitted_weight is not None and p.fitted_basis.endswith("fit")
        row = [p.name, declared, _num(p.fitted_weight), _num(p.stderr, 4) if from_fit else "-", p.status, p.proportion]
        if show_density:
            row += [_num(p.declared_density), _num(p.fitted_density), p.density]
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip())
    for p in report.parents:
        if p.note:
            lines.append(f"  {p.name}: {p.note}")
    bases = sorted({p.fitted_basis for p in report.parents if p.fitted_basis})
    if bases:
        lines.append(f"  fitted from: {'; '.join(bases)}")
    lines.append("")

    m = report.method
    lines.append(f"method:   declared {m.get('declared') or '(none)'}; best match {m.get('best_match')} ({m.get('result')})")
    if m.get("reading"):
        lines.append(f"          {m['reading']}")
    fitted = m.get("best_match") != "passthrough"  # name-matched fits say nothing about copied blocks
    tv = report.fit.get("task_vector") if fitted else None
    fw = report.fit.get("full_weights") if fitted else None
    if tv:
        lines.append(
            f"          task-vector fit: coefficients sum to {tv['sum']:.3f}, R2 {tv['r2']:.6f}"
            + ("" if tv["identifiable"] else f"; not all coefficients identifiable (condition number {tv['condition_number']:.3g})")
        )
    if fw:
        lines.append(f"          full-weight fit: weights sum to {fw['sum']:.3f}")
    if m.get("best_match") == "slerp":
        t = report.signatures["slerp"].get("t")
        lines.append(f"          SLERP t = {t:.3f} (0 = first parent, 1 = second)" + (f"; declared {m['declared_t']:g}: {m['t_result']}" if "t_result" in m else ""))
    if m.get("best_match") == "linear_per_layer":
        for row in report.fit.get("per_layer", []):
            coefs = ", ".join(_num(c) for c in row["coefficients"])
            lines.append(f"          layer {row['layer']}: {coefs}")
    if m.get("best_match") == "passthrough" or s.get("layer_counts_differ"):
        lm = report.signatures["passthrough"]
        lines.append(f"          layer map ({lm['layers_mapped']} of {lm['layers_total']} blocks found in a parent):")
        for row in lm["layers"]:
            where = f"{row['source']} block {row['source_layer']} ({row['status']})" if row["source"] else "no match"
            if row["also"]:
                where += " or " + ", ".join(f"{a['source']} block {a['source_layer']}" for a in row["also"])
            lines.append(f"            block {row['layer']} <- {where}")
        if "slices_result" in m:
            lines.append(f"          the layer map {m['slices_result']}")
    masked = report.signatures.get("masked") or {}
    if m.get("best_match") in ("ties", "dare", "dare_ties", "dare_linear") and masked.get("reading"):
        lines.append(f"          {masked['reading']}")

    r = report.residual
    if r:
        frac = r.get("unexplained_fraction")
        what = "not assessed per element (quantized files)" if frac is None else f"{pct(frac)} unexplained"
        lines.append(f"residual: {what}" + (" - above the detection limit" if r.get("above_noise") else ""))
        lines.append(f"          {r['detection_limit']}")
        if r.get("above_noise"):
            for row in r["top_tensors"][:3]:
                lines.append(
                    f"          {row['tensor']}: {row['share_of_unexplained']:.1%} of the unexplained energy"
                    + (f", stable rank {row['spectrum']['stable_rank']:.1f}" if row.get("spectrum") else "")
                )
            if r["spectrum"].get("reading"):
                lines.append(f"          {r['spectrum']['reading']}")
    lines.append("")
    flags = report.flags
    lines.append(f"flags:    {len(flags)}")
    for f in flags:
        lines.append(f"  [{f.id}] {f.title}")
    for f in report.findings:
        if f.severity == Severity.NOTE:
            lines.append(f"  note [{f.id}] {f.title}")
    for note in report.notes:
        lines.append(f"  note: {note}")
    lines.append("")
    lines.append("Weight-level evidence only. A finding is not proof of wrongdoing; no finding does not mean the model is safe.")
    return "\n".join(_ascii(line) for line in lines)


def run(args: argparse.Namespace) -> int:
    opened: list[TensorSource] = []
    try:
        inputs = build_inputs(args)
        merged = open_source(args.ft)
        opened.append(merged)
        base = None
        if args.base:
            base = open_source(args.base)
            opened.append(base)
        specs = []
        for p in inputs["parents"]:
            src = open_source(p["path"])
            opened.append(src)
            specs.append(ParentSpec(p["name"], src, declared=p["declared"], weight=p["weight"], density=p["density"]))
        report = check_merge(
            merged,
            specs,
            base=base,
            declared_method=inputs["method"],
            declared_t=inputs["t"],
            declared_slices=inputs["slices"] or None,
            missing_declared=inputs["missing"],
        )
    except _UsageError as exc:
        print(_ascii(f"ftscan merge-check: {exc}"), file=sys.stderr)
        return 2
    except ParseError as exc:
        print(_ascii(f"ftscan merge-check: cannot read a model file: {exc.code}: {exc.message}"), file=sys.stderr)
        return 2
    finally:
        for src in opened:
            src.close()
    data = report.to_json()
    if inputs["card_warnings"]:
        data["card_warnings"] = inputs["card_warnings"]
    text = json.dumps(data, indent=2, ensure_ascii=True, sort_keys=True)
    if args.out:
        try:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(_ascii(f"ftscan merge-check: cannot write {args.out}: {exc.strerror or exc}"), file=sys.stderr)
            return 2
    print(text if args.json else format_text(report))
    return 0

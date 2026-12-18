"""``ftscan delta``: weight delta of a derivative against its base."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from deltaftscan.delta.analyze import DeltaReport, analyze_delta
from deltaftscan.io import open_source
from deltaftscan.io.source import ParseError, Role

#: column order of the layer x role table
TABLE_ROLES = (
    Role.ATTN_Q,
    Role.ATTN_K,
    Role.ATTN_V,
    Role.ATTN_O,
    Role.MLP_GATE,
    Role.MLP_UP,
    Role.MLP_DOWN,
    Role.NORM,
)


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "delta",
        help="fingerprint the weight delta of a derivative and fit recipes to it",
        description="Compare a derivative with its base tensor by tensor: noise floor, spectra, "
        "recipe stack (identical, quantization, LoRA, abliteration, localised edit, dense). "
        "Weight-level evidence only.",
    )
    p.add_argument("--base", required=True, help="base model: GGUF file, safetensors file or model directory")
    p.add_argument("--ft", required=True, help="derivative, same formats")
    p.add_argument("--json", action="store_true", help="print the full JSON report instead of text")
    p.add_argument("--out", help="also write the full JSON report to this file")
    p.set_defaults(func=run)


def _ascii(text: object) -> str:
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def run(args: argparse.Namespace) -> int:
    sources = []
    try:
        for path in (args.base, args.ft):
            sources.append(open_source(path))
        report = analyze_delta(sources[0], sources[1])
    except ParseError as exc:
        print(_ascii(f"ftscan delta: cannot read input: {exc.code}: {exc.message}"), file=sys.stderr)
        return 2
    finally:
        for s in sources:
            s.close()
    body = json.dumps(report.to_json(), indent=2, ensure_ascii=True)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8", newline="\n") as f:
                f.write(body + "\n")
        except OSError as exc:
            print(_ascii(f"ftscan delta: cannot write {args.out}: {exc.strerror}"), file=sys.stderr)
            return 2
    print(body if args.json else _ascii(format_text(report)))
    return 0


def _cell(cell: Any) -> str:
    if cell is None:
        return "."
    if cell.delta_energy <= 0:
        return "0"
    ratio = cell.noise_ratio
    shown = "inf" if ratio is None else (f"{ratio:.2f}" if ratio < 100 else f"{ratio:.1e}")
    return f"{cell.rel_norm:.1e}/{shown}"


def format_table(report: DeltaReport) -> list[str]:
    """Layer x role table: relative delta norm / ratio to the predicted rounding noise."""
    grid = report.aggregates.grid
    roles = [r.value for r in TABLE_ROLES if any(r.value in row for row in grid.values())]
    rows = [["layer", *roles]]
    for key, row in grid.items():
        if key == "-":
            continue
        rows.append([key, *[_cell(row.get(r)) for r in roles]])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)) for r in rows] if len(rows) > 1 else []
    for role, cell in grid.get("-", {}).items():
        lines.append(f"{role} (outside the blocks): {_cell(cell)}")
    return lines


def _short(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        if len(value) > 12:
            return f"[{len(value)} values]"
        return "[" + ", ".join(_short(v) for v in value) + "]"
    if isinstance(value, dict):
        if len(value) > 6:
            return f"{{{len(value)} entries}}"
        return "{" + ", ".join(f"{k}: {_short(v)}" for k, v in value.items()) + "}"
    return str(value)


def format_text(report: DeltaReport) -> str:
    js = report.to_json()
    summary = js["summary"]
    lines = [
        f"base: {report.base_path}  ({report.base_format})",
        f"ft:   {report.ft_path}  ({report.ft_format})",
        f"tensors: {summary['tensors_compared']} compared "
        f"({summary['tensors_bit_identical']} bit-identical, {summary['tensors_value_identical']} value-identical), "
        f"{summary['tensors_skipped']} skipped",
        "",
        "relative delta norm / ratio to predicted rounding noise, by layer and role:",
        *format_table(report),
        "",
        f"recipe stack: {report.stack.label}",
    ]
    for i, step in enumerate(report.stack.steps, 1):
        r = step.recipe
        lines.append(f"  {i}. {r.name}: fit {r.fit}, {step.energy_fraction:.4%} of delta energy")
        for key, value in r.parameters.items():
            if key in ("direction", "rank_per_tensor", "alpha", "explained_fraction_per_matrix", "not_detectable"):
                continue
            if key == "edits":
                for e in value:
                    lines.append(
                        f"       {e['tensor']}: singular value {_short(e['singular_value'])} "
                        f"({_short(e['relative_to_base_norm'])} of the base norm, "
                        f"{_short(e['ratio_to_other_layers'])} x the other layers)"
                    )
                continue
            lines.append(f"       {key}: {_short(value)}")
        lines.append(f"       residual: {r.residual}")
    lines.append(f"recipe-explained fraction: {report.stack.explained_fraction:.6f}")
    lines.append(
        f"  reconstructed by closed-form recipes: {report.stack.reconstructed_fraction:.6f}; "
        f"described only (dense): {report.stack.described_fraction:.6f}"
    )
    un = js["stack"]["unexplained"]
    if un["energy"] > 0:
        lines.append(
            f"unexplained residual: {un['energy_fraction']:.4%} of delta energy, "
            f"{_short(un['noise_ratio'])} x the predicted noise norm of its tensors"
        )
        for loc in un["location"][:8]:
            lines.append(
                f"  {loc['tensor']}: {loc['energy_fraction']:.4%}, noise ratio {_short(loc['noise_ratio'])}, "
                f"{loc['rank_above_edge']} singular value(s) above the edge"
            )
    else:
        lines.append("unexplained residual: none above the rounding-noise floor")
    for item in report.stack.rejected:
        lines.append(f"not fitted to the remaining residual: {item['name']}: {item['reason']}")
    lines.append(f"escalation flags: {len(report.stack.flags)}")
    for flag in report.stack.flags:
        lines.append(f"  [{flag.id}] {flag.reason}")
        if "rows" in flag.evidence:
            lines.append(f"       rows: {_short(flag.evidence['rows'][:12])}")
    for s in report.skipped[:8]:
        lines.append(f"skipped: {s.name}: {s.reason} ({s.detail})")
    if len(report.skipped) > 8:
        lines.append(f"skipped: ... {len(report.skipped) - 8} more")
    lines.append("confidence: weight-level only. No flag means nothing was found by these tests, not that the model is safe.")
    lines.append(f"time: {report.seconds:.1f} s")
    return "\n".join(lines)

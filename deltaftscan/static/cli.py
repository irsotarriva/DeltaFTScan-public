"""``ftscan static``: Stage 1 static scan and structural diff of a pair."""

from __future__ import annotations

import argparse
import json
from typing import Any

from deltaftscan.report.schema import Severity
from deltaftscan.static._common import ascii_safe, esc_path
from deltaftscan.static.scan import StaticReport, Stage1Verdict, static_scan

#: process exit code per verdict
EXIT_CODES = {
    Stage1Verdict.PASS: 0,
    Stage1Verdict.STRUCTURAL_ANOMALY: 1,
    Stage1Verdict.ANALYSIS_BLOCKED: 3,
}
_ORDER = (Severity.BLOCK, Severity.FLAG, Severity.NOTE, Severity.INFO)


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "static",
        help="static scan and structural diff of a derivative against its base",
        description="Stage 1: file inventory, metadata, chat template, tokenizer and tensor structure of a "
        "derivative against its base. Nothing is executed, rendered or unpickled. "
        "Exit code: 0 pass, 1 structural anomaly, 3 analysis blocked.",
    )
    p.add_argument("--base", required=True, help="base model: GGUF file, safetensors file or model directory")
    p.add_argument("--ft", required=True, help="derivative: GGUF file, safetensors file or model directory")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    p.add_argument("--no-hash", action="store_true", help="skip the sha256 of every file in the inventory")
    p.set_defaults(func=run)


def format_text(report: StaticReport) -> str:
    """ASCII-only text report (file-supplied strings are escaped in the findings)."""
    counts = ", ".join(f"{len(report.by_severity(s))} {s.value}" for s in _ORDER)
    lines = [
        f"base:        {esc_path(report.base)}",
        f"derivative:  {esc_path(report.ft)}",
        f"verdict:     {report.verdict.value}",
        f"findings:    {counts}",
        f"comparable tensors:       {len(report.comparable_tensors)}",
        f"token changes listed for review: {len(report.token_changes)}",
    ]
    for side, inv in report.inventory.items():
        total = sum(f["size"] for f in inv["files"])
        lines.append(f"files ({side}): {len(inv['files'])}, {total:,} bytes")
    if report.not_run:
        lines.append("not run:     " + ", ".join(report.not_run))
    for severity in _ORDER:
        for f in report.by_severity(severity):
            lines.append("")
            lines.append(f"[{severity.value.upper()}] {ascii_safe(f.id)}")
            lines.append(f"    {ascii_safe(f.title)}")
            if f.detail:
                lines.append(f"    {ascii_safe(f.detail)}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    report = static_scan(args.base, args.ft, hash_files=not args.no_hash)
    if args.json:
        print(json.dumps(report.to_json(), indent=2, ensure_ascii=True))
    else:
        print(format_text(report))
    return EXIT_CODES[report.verdict]

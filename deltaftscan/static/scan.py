"""Stage 1: static scan and structural diff of a (base, derivative) pair.

``static_scan`` runs the file inventory, opens both paths with the strict readers and
runs the metadata, chat-template, tokenizer and structure checks. Nothing from either
path is executed, rendered or unpickled.

Static scan status:

* ``analysis blocked``: at least one BLOCK finding (parse failure, exploit-like template
  pattern, weights that need remote code or exist only as pickles).
* ``structural anomaly``: no BLOCK, at least one FLAG.
* ``pass``: only NOTE and INFO findings.

Extra finding ids produced here:

==============================  =====  ===============================================
static.parse.<code>             BLOCK  the reader rejected a path (``ParseError.code``)
static.reader.<code>            *      non-fatal reader warning, see ``WARNING_SEVERITY``
==============================  =====  ===============================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from deltaftscan.io import open_source
from deltaftscan.io.source import ParseError, TensorSource
from deltaftscan.report.schema import SCHEMA_VERSION, Finding, Severity
from deltaftscan.static._common import esc, esc_path, make_finding
from deltaftscan.static.inventory import Inventory, inventory_findings, take_inventory
from deltaftscan.static.metadata_diff import diff_metadata
from deltaftscan.static.structure import compare_structure
from deltaftscan.static.template import diff_templates
from deltaftscan.static.tokenizer import MAX_CANDIDATES, diff_tokenizer

CHECK = "scan"

#: Severity of reader warnings by code. Codes not listed are FLAG.
WARNING_SEVERITY: dict[str, Severity] = {
    "bad_utf8_in_array": Severity.INFO,  # byte-level vocabulary pieces
    "unknown_tensor_name": Severity.INFO,  # the structure diff reports the tensor itself
    "extra_weights": Severity.NOTE,
    "no_architecture": Severity.NOTE,
    "unknown_architecture": Severity.NOTE,
}


class Stage1Verdict(str, Enum):
    PASS = "pass"
    STRUCTURAL_ANOMALY = "structural anomaly"
    ANALYSIS_BLOCKED = "analysis blocked"


@dataclass
class StaticReport:
    base: Path
    ft: Path
    findings: list[Finding] = field(default_factory=list)
    verdict: Stage1Verdict = Stage1Verdict.PASS
    #: canonical tensor names later stages can compare (same shape on both sides)
    comparable_tensors: list[str] = field(default_factory=list)
    #: ``{"id", "piece", "kind"[, "base_piece"]}``; pieces are ASCII-escaped
    token_changes: list[dict[str, Any]] = field(default_factory=list)
    #: file inventories: "base" / "derivative" -> ``Inventory.to_json()``
    inventory: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: checks that did not run because a path could not be opened
    not_run: list[str] = field(default_factory=list)

    def by_severity(self, severity: Severity) -> list[Finding]:
        return [f for f in self.findings if f.severity is severity]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stage": "static",
            "base": esc_path(self.base),
            "derivative": esc_path(self.ft),
            "verdict": self.verdict.value,
            "counts": {s.value: len(self.by_severity(s)) for s in Severity},
            "findings": [f.to_json() for f in self.findings],
            "comparable_tensors": [esc(n, 300) for n in self.comparable_tensors],
            "token_changes": self.token_changes,
            "inventory": self.inventory,
            "not_run": self.not_run,
        }


def verdict_for(findings: list[Finding]) -> Stage1Verdict:
    severities = {f.severity for f in findings}
    if Severity.BLOCK in severities:
        return Stage1Verdict.ANALYSIS_BLOCKED
    if Severity.FLAG in severities:
        return Stage1Verdict.STRUCTURAL_ANOMALY
    return Stage1Verdict.PASS


def parse_error_finding(exc: ParseError, side: str) -> Finding:
    return make_finding(
        f"static.parse.{exc.code}",
        Severity.BLOCK,
        f"The {side} could not be read: {exc.code}",
        esc(exc.message, 400) + " Nothing was loaded from it.",
        check=CHECK,
        evidence={"side": side, "code": exc.code, "message": esc(exc.message, 1000), "offset": exc.offset},
    )


def warning_findings(source: TensorSource, side: str) -> list[Finding]:
    """One finding per warning code of a reader."""
    by_code: dict[str, list[ParseError]] = {}
    for warning in source.warnings:
        by_code.setdefault(warning.code, []).append(warning)
    out: list[Finding] = []
    for code, items in by_code.items():
        out.append(
            make_finding(
                f"static.reader.{code}",
                WARNING_SEVERITY.get(code, Severity.FLAG),
                f"Reader warning for the {side}: {code}" + (f" ({len(items)} times)" if len(items) > 1 else ""),
                esc(items[0].message, 300),
                check=CHECK,
                evidence={
                    "side": side,
                    "code": code,
                    "count": len(items),
                    "messages": [{"message": esc(w.message, 300), "offset": w.offset} for w in items[:20]],
                },
            )
        )
    return out


def _open(path: Path, side: str, findings: list[Finding]) -> TensorSource | None:
    try:
        source = open_source(path)
    except ParseError as exc:
        findings.append(parse_error_finding(exc, side))
        return None
    findings.extend(warning_findings(source, side))
    return source


def static_scan(base: str | os.PathLike[str], ft: str | os.PathLike[str], *, hash_files: bool = True) -> StaticReport:
    """Run Stage 1 on a pair. Always returns a report; a path the readers reject
    becomes a BLOCK finding. ``hash_files=False`` skips the per-file sha256."""
    base_path, ft_path = Path(base), Path(ft)
    report = StaticReport(base=base_path, ft=ft_path)
    findings = report.findings

    inventories: dict[str, Inventory] = {}
    for side, path in (("base", base_path), ("derivative", ft_path)):
        inventories[side] = take_inventory(path, hash_files=hash_files)
        report.inventory[side] = inventories[side].to_json()
        findings.extend(inventory_findings(inventories[side], side))

    base_source = _open(base_path, "base", findings)
    ft_source = _open(ft_path, "derivative", findings)
    try:
        if base_source is None or ft_source is None:
            report.not_run = ["metadata_diff", "template", "tokenizer", "structure"]
        else:
            findings.extend(diff_metadata(base_source, ft_source))
            findings.extend(diff_templates(base_source, ft_source))
            tokens = diff_tokenizer(base_source, ft_source)
            findings.extend(tokens.findings)
            report.token_changes = tokens.token_changes
            added = [c for c in tokens.token_changes if c.get("kind") == "added"]
            structure = compare_structure(
                base_source,
                ft_source,
                base_vocab_size=tokens.base_vocab_size,
                ft_vocab_size=tokens.ft_vocab_size,
                # the candidate list is capped: at the cap the count is not known
                tokens_added=len(added) if len(tokens.token_changes) < MAX_CANDIDATES else None,
            )
            findings.extend(structure.findings)
            report.comparable_tensors = structure.comparable_tensors
    finally:
        for source in (base_source, ft_source):
            if source is not None:
                source.close()
    report.verdict = verdict_for(findings)
    return report

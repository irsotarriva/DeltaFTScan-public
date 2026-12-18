"""Helpers for the Stage 1 tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deltaftscan.report.schema import Finding, Severity

ESCALATED = (Severity.FLAG, Severity.BLOCK)


def ids(findings: list[Finding], *severities: Severity) -> set[str]:
    """Finding ids, optionally only those of the given severities."""
    return {f.id for f in findings if not severities or f.severity in severities}


def escalated(findings: list[Finding]) -> set[str]:
    """Ids of the FLAG and BLOCK findings."""
    return ids(findings, *ESCALATED)


def one(findings: list[Finding], fid: str) -> Finding:
    hits = [f for f in findings if f.id == fid]
    assert len(hits) == 1, f"expected one {fid}, got {[f.id for f in findings]}"
    return hits[0]


def edit_json(path: Path, **changes: Any) -> None:
    """Set (or with value ``...`` remove) top-level keys of a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def assert_json_ascii(report_json: dict[str, Any]) -> None:
    """The report serialises, and every string in it is printable ASCII."""
    text = json.dumps(report_json, ensure_ascii=False)
    assert all(32 <= ord(c) < 127 for c in text), "non-ASCII or control character in the report"

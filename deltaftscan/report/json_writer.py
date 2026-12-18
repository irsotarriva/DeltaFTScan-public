"""``report.json``: the machine-readable pair report.

Layout (``schema_version`` is ``deltaftscan.report.schema.SCHEMA_VERSION``)::

    {
      "schema_version", "kind": "pair_report", "notice",
      "tool": {"name", "version"},
      "inputs": {"base", "derivative", "card", "adapter_config", "parents", "files_hashed"},
      "summary": {...},              # the flat spreadsheet row, see report.build
      "plain_summary": [...],        # the sentences of the Markdown summary
      "static": {...},               # StaticReport.to_json()
      "delta": {...} | null,         # DeltaReport.rounded()
      "detection_limits": {...} | null,
      "merge": {...} | null,         # MergeReport.to_json()
      "claims": {"claims": [...], "warnings": [...]},   # with quotes
      "verdicts": [{"claim", "verdict", "measured", "finding_ids"}],
      "not_tested": [{"item", "reason"}],
      "notes": [...],
      "result_hash": "<sha256>",
      "run": {"command", "started_utc", "finished_utc", "seconds", "delta_source"}
    }

``result_hash`` is the sha256 of the deterministic part: everything above except
``run`` (command line, timestamps, where the delta came from) and except the
absolute paths of the inputs (``PATH_KEYS``), so that a second runner with the same
files in another folder gets the same hash. File names inside a model directory,
sizes and sha256 values are part of it. Floats are already rounded to a fixed number
of significant digits by the stages.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from deltaftscan.report.build import PairReport
from deltaftscan.report.schema import NOTICE, SCHEMA_VERSION, ClaimVerdict

KIND = "pair_report"

#: Locations of absolute paths in the body: left out of the hash.
PATH_KEYS: tuple[tuple[str, ...], ...] = (
    ("inputs", "base", "path"),
    ("inputs", "derivative", "path"),
    ("inputs", "card", "path"),
    ("inputs", "adapter_config", "path"),
    ("inputs", "parents", "*", "path"),
    ("summary", "model_path"),
    ("summary", "base_path"),
    ("static", "base"),
    ("static", "derivative"),
    ("static", "inventory", "base", "root"),
    ("static", "inventory", "derivative", "root"),
    ("delta", "base", "path"),
    ("delta", "ft", "path"),
    ("merge", "base"),
    ("merge", "merged"),
    ("merge", "parents", "*", "path"),
)


def verdict_json(v: ClaimVerdict) -> dict[str, Any]:
    return {
        "claim": None if v.claim is None else v.claim.to_json(),
        "verdict": v.verdict.value,
        "measured": v.measured,
        "finding_ids": list(v.finding_ids),
    }


def _drop(node: Any, keys: tuple[str, ...]) -> None:
    if not keys or node is None:
        return
    head, rest = keys[0], keys[1:]
    if head == "*":
        if isinstance(node, list):
            for item in node:
                _drop(item, rest)
        return
    if not isinstance(node, dict) or head not in node:
        return
    if rest:
        _drop(node[head], rest)
    else:
        del node[head]


def hashed_part(body: dict[str, Any]) -> dict[str, Any]:
    """The deterministic part of a report body: without ``run``, ``result_hash`` and
    the absolute input paths."""
    out = copy.deepcopy({k: v for k, v in body.items() if k not in ("run", "result_hash")})
    for keys in PATH_KEYS:
        _drop(out, keys)
    return out


def result_hash(body: dict[str, Any]) -> str:
    text = json.dumps(hashed_part(body), sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def to_json(report: PairReport) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "notice": NOTICE,
        "tool": {"name": "deltaftscan", "version": report.tool_version},
        "inputs": report.inputs,
        "summary": report.summary,
        "plain_summary": list(report.plain_summary),
        "static": report.static,
        "delta": report.delta,
        "detection_limits": report.limits,
        "merge": report.merge,
        "claims": report.claims,
        "verdicts": [verdict_json(v) for v in report.verdicts],
        "not_tested": list(report.not_tested),
        "notes": list(report.notes),
    }
    body["result_hash"] = result_hash(body)
    body["run"] = {
        "command": list(report.command),
        "started_utc": report.started,
        "finished_utc": report.finished,
        "seconds": round(report.seconds, 3),
        "delta_source": report.delta_source,
    }
    return body


def dumps(report: PairReport) -> str:
    return json.dumps(to_json(report), indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def write_json(report: PairReport, path: str | os.PathLike[str]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps(report))
    return out

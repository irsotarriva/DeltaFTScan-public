"""``report.md``: the human-readable pair report.

Section order: title with both model identities, the fixed notice, plain-language
summary, static findings, weight delta, card check, measured but not
declared, not tested, reproduction.

Untrusted text. Card quotes, claim values, token pieces, tensor and file names and
everything derived from them (finding titles, verdict sentences) reach the page only
through ``md`` (prose) or ``code`` (identifiers). ``md`` puts the text on one line,
truncates it, and escapes what Markdown or HTML would interpret: ``<`` ``>`` ``&``,
pipes, backticks, brackets (links and images), emphasis marks, heading marks and
bare URLs. Control and invisible characters are shown as ``\\uXXXX``. The structure of
the page (headings, tables, lists) is written by this module only.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from deltaftscan.delta.cli import TABLE_ROLES, _short
from deltaftscan.report.build import PairReport
from deltaftscan.report.schema import NOTICE, ClaimVerdict, Verdict

MAX_QUOTE_CHARS = 240
MAX_TEXT_CHARS = 1200
MAX_VALUE_CHARS = 80
MAX_FINDING_ROWS = 60
MAX_TOKENS_LISTED = 32
#: this many not-testable claims of one kind with the same reason share one table row
GROUP_FROM = 3

_ESCAPES = {
    "\\": "\\\\",
    "`": "\\`",
    "*": "\\*",
    "[": "\\[",
    "]": "\\]",
    "<": "&lt;",
    ">": "&gt;",
    "&": "&amp;",
    "|": "\\|",
    "#": "\\#",
    "~": "\\~",
    "!": "\\!",
    "@": "\\@",
    "$": "\\$",
}
#: zero-width and bidirectional controls, shown as escapes
_INVISIBLE = set(range(0x200B, 0x2010)) | set(range(0x2028, 0x2030)) | set(range(0x2060, 0x2070)) | {0xFEFF, 0x00AD}
_URL = re.compile(r"(?i)\b([a-z][a-z0-9+.-]{1,15}):(?=//)")
_WWW = re.compile(r"(?i)\bwww\.")


def _one_line(text: object, limit: int | None) -> tuple[str, int]:
    s = " ".join(str(text).split())
    full = len(s)
    if limit is not None and full > limit:
        s = s[:limit].rstrip()
    return s, full


def md(text: object, limit: int | None = MAX_TEXT_CHARS) -> str:
    """Untrusted text as inert one-line Markdown."""
    s, full = _one_line(text, limit)
    out: list[str] = []
    for i, ch in enumerate(s):
        o = ord(ch)
        if o < 32 or 127 <= o < 160 or o in _INVISIBLE:
            out.append(f"\\\\u{o:04x}")
        elif ch == "_":
            before = s[i - 1] if i > 0 else " "
            after = s[i + 1] if i + 1 < len(s) else " "
            out.append("_" if before.isalnum() and after.isalnum() else "\\_")
        else:
            out.append(_ESCAPES.get(ch, ch))
    escaped = _WWW.sub(lambda m: m.group(0)[:-1] + "\\.", _URL.sub(lambda m: m.group(1) + "\\:", "".join(out)))
    if len(s) < full:
        escaped += f" ... ({full} characters, truncated)"
    return escaped


def code(text: object, limit: int | None = 200) -> str:
    """An identifier (tensor name, finding id, path, hash) as a code span. Nothing can
    be escaped inside a code span, so a string with a backtick or with ``<``, ``>``
    or ``&`` is written as escaped prose instead: no raw angle bracket from a file or
    a card reaches the page, whatever the renderer does with code spans."""
    s, full = _one_line(text, limit)
    if any(c in s for c in "`<>&"):
        return md(text, limit)
    s = "".join(f"\\u{ord(c):04x}" if ord(c) < 32 or 127 <= ord(c) < 160 or ord(c) in _INVISIBLE else c for c in s)
    s = s.replace("|", "\\|")
    if len(s) < full:
        s += "..."
    return f"`{s}`" if s else ""


def table(headers: list[str], rows: list[list[str]], align: str = "") -> list[str]:
    """A GFM table. Cells must already be escaped."""
    marks = [":--" if a == "l" else "--:" for a in (align or "l" * len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(marks) + " |"]
    lines += ["| " + " | ".join(cell if cell else " " for cell in row) + " |" for row in rows]
    return lines


def _bytes(n: Any) -> str:
    return f"{int(n):,} bytes" if isinstance(n, (int, float)) else "size unknown"


def _pct(x: Any) -> str:
    if not isinstance(x, (int, float)):
        return "n/a"
    if x in (0, 1):
        return "0%" if x == 0 else "100%"
    if 0 < x < 1e-4:
        return "under 0.01%"
    if 0.9999 < x < 1:
        return "over 99.99%"
    return f"{x:.2%}"


def _num(x: Any, spec: str = ".3g") -> str:
    return format(x, spec) if isinstance(x, (int, float)) and not isinstance(x, bool) else "n/a"


# ---------------------------------------------------------------------------- title


def _identity_lines(label: str, ident: dict[str, Any], fmt: str | None) -> list[str]:
    files = ident.get("files", [])
    what = f"{len(files)} file(s), {_bytes(ident.get('total_bytes'))}"
    if fmt:
        what = f"{fmt}, {what}"
    lines = [f"- **{label}:** {md(ident.get('name'))} ({what}), path {code(ident.get('path'), 400)}"]
    if ident.get("revision"):
        lines.append(f"  - revision note ({code('REVISION.txt')}): {md(ident['revision'], 200)}")
    return lines


def _title(report: PairReport) -> list[str]:
    inputs = report.inputs
    delta = report.delta or {}
    lines = [f"# Pair scan: {md(report.summary['model'], 120)} against {md(report.summary['base'], 120)}", ""]
    lines += _identity_lines("Derivative", inputs["derivative"], (delta.get("ft") or {}).get("format"))
    lines += _identity_lines("Base (as supplied)", inputs["base"], (delta.get("base") or {}).get("format"))
    card = inputs.get("card")
    if card:
        lines.append(f"- **Card:** {code(card.get('path'), 400)} ({_bytes(card.get('size'))})")
    else:
        lines.append("- **Card:** none supplied")
    if inputs.get("adapter_config"):
        lines.append(f"- **Adapter config:** {code(inputs['adapter_config'].get('path'), 400)}")
    for parent in inputs.get("parents", []):
        lines.append(f"- **Parent {md(parent.get('name'), 80)}:** {code(parent.get('path'), 400)} ({_bytes(parent.get('total_bytes'))})")
    lines.append(f"- **Tool:** deltaftscan {md(report.tool_version, 40)}, run started {md(report.started, 40)}")
    return lines


# --------------------------------------------------------------------------- static

_SEVERITY_ORDER = ("block", "flag", "note", "info")


def _static(report: PairReport) -> list[str]:
    st = report.static
    counts = st.get("counts", {})
    lines = ["## Static findings", ""]
    lines.append(
        f"Verdict of the static scan: **{md(st.get('verdict'))}**. Findings: "
        + ", ".join(f"{counts.get(s, 0)} {s}" for s in _SEVERITY_ORDER)
        + f". {len(st.get('comparable_tensors', []))} tensors have the same name and shape on both sides."
    )
    lines.append("")
    lines.append(
        "Nothing from either path was executed, rendered or unpickled. 'block' means later stages must not run, "
        "'flag' an unexplained difference, 'note' a difference of an expected kind, 'info' a recorded fact."
    )
    findings = st.get("findings", [])
    shown = [f for f in findings if f.get("severity") in ("block", "flag", "note")]
    shown.sort(key=lambda f: _SEVERITY_ORDER.index(f.get("severity")))
    if shown:
        rows = []
        for f in shown[:MAX_FINDING_ROWS]:
            text = md(f.get("title"), 300)
            if f.get("detail"):
                text += " " + md(f["detail"], 400)
            rows.append([md(f.get("severity")), code(f.get("id")), text])
        lines += ["", *table(["Severity", "Finding", "What was measured"], rows)]
        if len(shown) > MAX_FINDING_ROWS:
            lines += ["", f"{len(shown) - MAX_FINDING_ROWS} more findings are in report.json."]
    else:
        lines += ["", "No finding above 'info'."]
    info = sorted({f.get("id") for f in findings if f.get("severity") == "info"})
    if info:
        lines += ["", "Recorded facts (info): " + ", ".join(code(i) for i in info) + "."]
    tokens = st.get("token_changes", [])
    if tokens:
        listed = ", ".join(f"{t.get('id')} {code(t.get('piece'), 60)} ({md(t.get('kind'), 20)})" for t in tokens[:MAX_TOKENS_LISTED])
        more = f" and {len(tokens) - MAX_TOKENS_LISTED} more" if len(tokens) > MAX_TOKENS_LISTED else ""
        lines += [
            "",
            f"Tokens added or re-mapped relative to the base ({len(tokens)}): {listed}{more}. Their behavioural effects were not tested.",
        ]
    if st.get("not_run"):
        lines += ["", "Static checks that did not run: " + ", ".join(md(c) for c in st["not_run"]) + "."]
    return lines


# ---------------------------------------------------------------------------- delta


def _cell(cell: dict[str, Any] | None) -> str:
    if cell is None:
        return "."
    if not (cell.get("delta_energy") or 0) > 0:
        return "0"
    ratio = cell.get("noise_ratio")
    shown = "inf" if ratio is None else (f"{ratio:.2f}" if ratio < 100 else f"{ratio:.1e}")
    return f"{cell.get('rel_norm', 0.0):.1e} / {shown}"


def _grid(delta: dict[str, Any]) -> list[str]:
    grid = delta.get("aggregates", {}).get("grid", {})
    roles = [r.value for r in TABLE_ROLES if any(r.value in row for row in grid.values())]
    rows = [[md(key), *[_cell(row.get(r)) for r in roles]] for key, row in grid.items() if key != "-"]
    lines: list[str] = []
    if rows and roles:
        lines += table(["layer", *roles], rows, "r" * (len(roles) + 1))
    for role, cell in grid.get("-", {}).items():
        lines += ["", f"Outside the blocks, {md(role)}: {_cell(cell)}."]
    return lines


def _roles(delta: dict[str, Any]) -> list[str]:
    by_role = delta.get("aggregates", {}).get("by_role", {})
    rows = []
    for role, cell in sorted(by_role.items(), key=lambda kv: -(kv[1].get("delta_energy") or 0.0)):
        ratio = cell.get("noise_ratio")
        rows.append(
            [
                md(role),
                str(cell.get("tensors")),
                _pct(cell.get("energy_share")),
                _num(cell.get("rel_norm"), ".2e"),
                "inf" if ratio is None else _num(ratio, ".3g"),
            ]
        )
    return table(["role", "tensors", "share of delta energy", "relative delta norm", "ratio to rounding noise"], rows, "lrrrr")


_SKIP_PARAMETERS = (
    "direction",
    "rank_per_tensor",
    "alpha",
    "explained_fraction_per_matrix",
    "not_detectable",
    "edits",
    "pooled_eigenvalues",
    "layers_per_role",
    "energy_by_layer",
    "energy_by_role",
)


def _stack(delta: dict[str, Any]) -> list[str]:
    stack = delta.get("stack", {})
    lines: list[str] = []
    for i, step in enumerate(stack.get("steps", []), 1):
        lines.append(f"{i}. **{md(step.get('name'))}**: fit '{md(step.get('fit'))}', {_pct(step.get('energy_fraction'))} of the delta energy.")
        params = step.get("parameters", {})
        for e in params.get("edits", []):
            lines.append(
                f"   - {code(e.get('tensor'))}: singular value {_num(e.get('singular_value'), '.4g')} "
                f"({_num(e.get('relative_to_base_norm'), '.3g')} of the base norm, "
                f"{_num(e.get('ratio_to_other_layers'), '.3g')} x the other layers of the role)"
            )
        shown = [f"{md(k)}: {md(_short(v), 200)}" for k, v in params.items() if k not in _SKIP_PARAMETERS]
        if shown:
            lines.append("   - parameters: " + "; ".join(shown))
        lines.append(f"   - residual of this fit: {md(step.get('residual'), 300)}")
        for note in step.get("notes", [])[:4]:
            lines.append(f"   - limit: {md(note, 300)}")
    if not lines:
        lines.append("No recipe step was fitted.")
    return lines


def _limits(report: PairReport) -> list[str]:
    lim = report.limits
    lines = ["### Detection limits", ""]
    if not lim:
        lines.append(
            "The smallest change this scan could have seen: the compared files carry no rounding noise, so the "
            "limit is the numerical floor of the arithmetic (about 1e-5 of the largest singular value of each delta)."
        )
        return lines
    lines.append(
        f"The smallest change this scan could have seen, relative to the norm of a matrix (over {lim['matrices']} "
        "matrices that carry rounding noise):"
    )
    lines.append("")
    lines.append(
        f"- a rank-1 change (one direction, such as a single edit or one LoRA component): median "
        f"{lim['rank1_relative_median']:.2e}, range {lim['rank1_relative_min']:.2e} to {lim['rank1_relative_max']:.2e};"
    )
    lines.append(
        f"- a dense change (spread over all directions): median {lim['dense_relative_median']:.2e}, range "
        f"{lim['dense_relative_min']:.2e} to {lim['dense_relative_max']:.2e}."
    )
    lines.append("")
    lines.append("Smaller changes are not excluded by this report. The limit of each tensor is in report.json.")
    return lines


def _delta(report: PairReport) -> list[str]:
    lines = ["## Weight delta", ""]
    delta = report.delta
    if delta is None:
        lines.append(f"Not analysed: {md(report.delta_source.removeprefix('not run: '))}.")
        return lines
    s = delta.get("summary", {})
    summary = report.summary
    lines.append(
        f"{s.get('tensors_compared')} tensors compared ({s.get('tensors_bit_identical')} bit-identical, "
        f"{s.get('tensors_value_identical')} with the same values in another encoding), {s.get('tensors_skipped')} "
        f"not compared. The whole delta is {_pct(summary.get('delta_relative_norm'))} of the norm of the base weights. "
        "Evidence level: weight-level only."
    )
    lines += ["", "### Fingerprint by layer and role", ""]
    lines.append(
        "Each cell: relative norm of the delta / its ratio to the rounding noise predicted from the files "
        "(about 1 means rounding only; '0' no difference; '.' no such tensor)."
    )
    lines += ["", *_grid(delta)]
    lines += ["", "### Energy by role", "", *_roles(delta)]
    lines += ["", "### Recipe stack", ""]
    lines.append(
        f"Detected stack: **{md(delta.get('stack', {}).get('label'))}** (in order of detection, which need not be the "
        "order in which the changes were made)."
    )
    lines += ["", *_stack(delta), ""]
    lines.append(
        f"- Reproduced by closed-form recipes (LoRA, abliteration, edit, rounding"
        f"{', merge' if summary.get('merge_explained_fraction') is not None else ''}): "
        f"**{_pct(summary.get('reconstructed_fraction'))}** of the delta energy."
    )
    lines.append(
        f"- Described only (dense change: located and measured, not reproduced by a recipe): "
        f"**{_pct(summary.get('described_fraction'))}**."
    )
    lines.append(f"- Unexplained (above the rounding-noise floor, fits no recipe): **{_pct(summary.get('unexplained_fraction'))}**.")
    if summary.get("merge_explained_fraction") is not None:
        lines.append(
            f"- The stack has no merge step: a merge looks dense to it. The merge check reproduces "
            f"{_pct(summary.get('merge_explained_fraction'))} of the delta from the supplied parents; that share is "
            "counted as reconstructed above, not as described."
        )
    unexplained = delta.get("stack", {}).get("unexplained", {})
    for loc in unexplained.get("location", [])[:8]:
        lines.append(
            f"  - {code(loc.get('tensor'))}: {_pct(loc.get('energy_fraction'))} of the delta energy, "
            f"{_num(loc.get('noise_ratio'))} x the predicted noise, {loc.get('rank_above_edge')} singular value(s) above the edge"
        )
    flags = delta.get("stack", {}).get("escalation_flags", [])
    lines += ["", "### Escalation flags", ""]
    if flags:
        for flag in flags:
            lines.append(f"- {code(flag.get('id'))}: {md(flag.get('reason'), 400)}")
        lines += ["", "A flag marks a change that these tests cannot attribute to a declared recipe. It says nothing about why the change is there."]
    else:
        lines.append("None.")
    if report.merge is not None:
        lines += ["", *_merge(report.merge)]
    lines += ["", *_limits(report)]
    return lines


def _merge(merge: dict[str, Any]) -> list[str]:
    lines = ["### Merge check", ""]
    method = merge.get("method", {})
    lines.append(
        f"Declared method: {md(method.get('declared') or 'none')}; best-matching signature: "
        f"{md(method.get('best_match'))} ({md(method.get('result'))}). {md(method.get('reading') or '', 400)}"
    )
    rows = []
    for p in merge.get("parents", []):
        rows.append(
            [
                md(p.get("name"), 80),
                "yes" if p.get("declared") else "no",
                md(_short(p.get("declared_weight")) if p.get("declared_weight") is not None else "-", 40),
                _num(p.get("fitted_weight"), ".3f") if p.get("fitted_weight") is not None else "-",
                md(p.get("status")),
                md(p.get("proportion")),
            ]
        )
    if rows:
        lines += ["", *table(["parent", "declared", "declared weight", "fitted weight", "in the weights", "proportion"], rows)]
    residual = merge.get("residual") or {}
    if residual:
        frac = residual.get("unexplained_fraction")
        what = "not assessed per element" if frac is None else f"{_pct(frac)} of the merged delta is not explained by the supplied parents"
        lines += ["", f"Residual: {what}. {md(residual.get('detection_limit') or '', 400)}"]
    for note in merge.get("notes", []):
        lines.append(f"- {md(note, 400)}")
    return lines


# ------------------------------------------------------------------------ card check


def _value(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, sort_keys=True)
    return md(text, MAX_VALUE_CHARS)


def _quote(claim: Any) -> str:
    if not claim.quote:
        return ""
    return f"\"{md(claim.quote, MAX_QUOTE_CHARS)}\" ({md(claim.source, 30)})"


def _card_rows(verdicts: list[ClaimVerdict]) -> list[list[str]]:
    groups: dict[tuple[str, str], list[ClaimVerdict]] = {}
    for v in verdicts:
        if v.verdict is Verdict.NOT_TESTABLE:
            groups.setdefault((v.claim.kind.value, v.measured), []).append(v)  # type: ignore[union-attr]
    rows: list[list[str]] = []
    done: set[tuple[str, str]] = set()
    for v in verdicts:
        claim = v.claim
        assert claim is not None
        key = (claim.kind.value, v.measured)
        group = groups.get(key, []) if v.verdict is Verdict.NOT_TESTABLE else []
        if len(group) >= GROUP_FROM:
            if key in done:
                continue
            done.add(key)
            values = ", ".join(_value(g.claim.value) for g in group[:3])  # type: ignore[union-attr]
            rows.append(
                [
                    f"{md(claim.kind.value)} ({len(group)} claims): {values}, ...",
                    _quote(claim) + f" and {len(group) - 1} more",
                    v.verdict.value,
                    md(v.measured),
                ]
            )
            continue
        emphasis = "**" if v.verdict in (Verdict.CONTRADICTED, Verdict.PARTLY) else ""
        rows.append([f"{md(claim.kind.value)}: {_value(claim.value)}", _quote(claim), f"{emphasis}{v.verdict.value}{emphasis}", md(v.measured)])
    return rows


def _card(report: PairReport) -> list[str]:
    lines = ["## Card check", ""]
    claim_verdicts = [v for v in report.verdicts if v.claim is not None]
    s = report.summary
    if not report.card_supplied:
        lines.append("No card supplied." + (" The claims below come from the derivative's own metadata." if claim_verdicts else ""))
    else:
        lines.append(
            "Each claim found in the card, the card text it came from, and what the tests measured. The card is read "
            "as data; a verdict is about the supplied files and uses weight-level and file-level evidence only."
        )
    lines.append("")
    lines.append(
        f"Verdicts: {s['card_confirmed']} confirmed, {s['card_partly_confirmed']} partly confirmed, "
        f"{s['card_contradicted']} contradicted, {s['card_not_testable']} not testable, {s['card_not_stated']} not stated "
        "(measured, not declared: next section)."
    )
    if claim_verdicts:
        lines += ["", *table(["Claim", "Card text", "Verdict", "What was measured"], _card_rows(claim_verdicts))]
    warnings = report.claims.get("warnings", [])
    if warnings:
        lines += ["", "Notes from reading the card: " + "; ".join(md(w, 200) for w in warnings[:8]) + "."]
    return lines


def _not_declared(report: PairReport) -> list[str]:
    lines = ["## Measured but not declared", ""]
    items = [v for v in report.verdicts if v.claim is None]
    if not items:
        lines.append("Nothing: every measured change is covered by a claim of the card." if report.card_supplied else "Nothing was measured that would need a declaration.")
        return lines
    lines.append(
        "These were measured and are not covered by any claim. Many cards are incomplete; an undeclared change is "
        "reported as undeclared and nothing more."
    )
    lines.append("")
    for v in items:
        ids = ", ".join(code(i) for i in v.finding_ids)
        lines.append(f"- {md(v.measured)}" + (f" ({ids})" if ids else ""))
    return lines


def _not_tested(report: PairReport) -> list[str]:
    lines = ["## Not tested, and why", ""]
    for item in report.not_tested:
        lines.append(f"- {md(item['item'], 300)}: {md(item['reason'], 400)}.")
    n = report.summary["card_not_testable"]
    if n:
        lines += ["", f"{n} claim(s) of the card are not testable with these tests; each reason is in the card check table."]
    return lines


# --------------------------------------------------------------------- reproduction


def _command(argv: list[str]) -> str:
    parts = []
    for arg in argv:
        arg = " ".join(str(arg).split()).replace("`", "'").replace("<", "(").replace(">", ")")
        parts.append(f'"{arg}"' if " " in arg or not arg else arg)
    return " ".join(parts)


def _reproduction(report: PairReport, result_hash: str) -> list[str]:
    lines = ["## Reproduction", ""]
    lines.append(f"- Tool: deltaftscan {md(report.tool_version, 40)}")
    lines.append("- Command:")
    lines += ["", "      " + _command(report.command), ""]
    lines.append(f"- Result hash (sha256 of the deterministic part of report.json): {code(result_hash)}")
    lines.append(f"- Weight delta: {md(report.delta_source, 400)}")
    lines.append(f"- Started {md(report.started, 40)}, finished {md(report.finished, 40)} (UTC), {report.seconds:.1f} s")
    rows = []
    sides = [("base", report.inputs["base"]), ("derivative", report.inputs["derivative"])]
    sides += [(f"parent {p.get('name')}", p) for p in report.inputs.get("parents", [])]
    for label, ident in sides:
        for f in ident.get("files", []):
            rows.append([md(label, 60), code(f.get("path"), 120), f"{int(f.get('size') or 0):,}", code(f.get("sha256") or "not hashed")])
    for label in ("card", "adapter_config"):
        ident = report.inputs.get(label)
        if ident:
            rows.append([label.replace("_", " "), code(ident.get("name"), 120), f"{int(ident.get('size') or 0):,}", code(ident.get("sha256") or "not hashed")])
    lines += ["", *table(["Input", "File", "Bytes", "sha256"], rows[:200], "llrl")]
    if len(rows) > 200:
        lines += ["", f"{len(rows) - 200} more files are in report.json."]
    lines += [
        "",
        "The same files and the same tool version give the same result hash. Timestamps, the command line and "
        "absolute paths are not part of it.",
    ]
    return lines


# ----------------------------------------------------------------------------- main


def render(report: PairReport, result_hash: str = "") -> str:
    lines = _title(report)
    lines += ["", "> " + NOTICE, ""]
    lines += ["## Summary", ""]
    lines += [md(sentence, 1500) for sentence in report.plain_summary]
    for note in report.notes:
        lines += ["", md(note, 600)]
    for section in (_static, _delta, _card, _not_declared, _not_tested):
        lines += ["", *section(report)]
    lines += ["", *_reproduction(report, result_hash), ""]
    return "\n".join(lines)


def write_md(report: PairReport, path: str | os.PathLike[str], result_hash: str = "") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(report, result_hash))
    return out

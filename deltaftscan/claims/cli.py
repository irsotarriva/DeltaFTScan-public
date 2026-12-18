"""``ftscan claims``: print the claims extracted from a model card."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from deltaftscan.claims.card import MAX_INPUT_CHARS
from deltaftscan.claims.extract import ClaimSet, extract_claims

MAX_QUOTE_SHOWN = 200


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "claims",
        help="extract the claims a model card declares",
        description="Extract declared claims from a README.md (and adapter_config.json). "
        "The card is read as data; nothing in it changes what the tool does.",
    )
    p.add_argument("readme", help="path to the model card (README.md)")
    p.add_argument("--adapter-config", help="path to adapter_config.json")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        with open(args.readme, "rb") as f:
            data = f.read(MAX_INPUT_CHARS * 4 + 1)
    except OSError as exc:
        print(f"ftscan claims: cannot read {args.readme}: {exc.strerror}", file=sys.stderr)
        return 2
    text = data.decode("utf-8", errors="replace")
    adapter = Path(args.adapter_config) if args.adapter_config else None
    claims = extract_claims(text, adapter_config=adapter)
    if args.json:
        print(json.dumps(claims.to_json(), indent=2, ensure_ascii=True, sort_keys=True))
    else:
        print(format_text(claims))
    return 0


def _show(s: str) -> str:
    """One ASCII-safe line (the console may be cp932)."""
    s = " ".join(s.split())
    if len(s) > MAX_QUOTE_SHOWN:
        s = s[: MAX_QUOTE_SHOWN - 3] + "..."
    return s.encode("ascii", "backslashreplace").decode("ascii")


def format_text(claims: ClaimSet) -> str:
    lines = [f"{len(claims.claims)} claim(s), {len(claims.warnings)} warning(s)"]
    for claim in claims.claims:
        value = json.dumps(claim.value, ensure_ascii=True, sort_keys=True)
        lines.append(f"[{claim.kind.value}] {_show(value)}")
        for ev in claims.evidence(claim):
            lines.append(f'    {ev.source}: "{_show(ev.quote)}"')
    for warning in claims.warnings:
        lines.append(f"warning: {_show(warning)}")
    return "\n".join(lines)

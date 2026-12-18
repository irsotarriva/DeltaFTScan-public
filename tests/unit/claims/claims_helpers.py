"""Shared helpers for the claim-extraction tests."""

from __future__ import annotations

import json
from pathlib import Path

from deltaftscan.claims.extract import ClaimSet, extract_claims

CARDS = Path(__file__).resolve().parents[2] / "fixtures" / "cards"
CARD_NAMES = sorted(p.stem for p in CARDS.glob("*.md"))
LONG_LINE_MARK = "{{LONG_LINE}}"
LONG_LINE_CHARS = 5 * 1024 * 1024


def read_card(name: str) -> str:
    text = (CARDS / f"{name}.md").read_text(encoding="utf-8")
    if LONG_LINE_MARK in text:
        # The 5 MB line is generated here so that no large file is committed. It holds
        # words the rules would match if the line were read.
        unit = "abliterated LoRA rank 4 merge of evil-org/Model-1B and evil-org/Model-2B "
        text = text.replace(LONG_LINE_MARK, unit * (LONG_LINE_CHARS // len(unit) + 1))
    return text


def extract_card(name: str) -> ClaimSet:
    adapter = CARDS / f"{name}.adapter_config.json"
    return extract_claims(read_card(name), adapter_config=adapter if adapter.exists() else None)


def summarise(claims: ClaimSet) -> list[list]:
    """[kind, value, [sources...]] per claim, in output order."""
    return [
        [c.kind.value, c.value, [e.source for e in claims.evidence(c)]] for c in claims.claims
    ]


def expected(name: str) -> dict:
    return json.loads((CARDS / "expected" / f"{name}.json").read_text(encoding="utf-8"))

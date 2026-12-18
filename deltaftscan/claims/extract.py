"""Turn a model card and its sibling config files into a de-duplicated ``ClaimSet``.

Order of sources (and so of claims): front matter, adapter_config.json, mergekit YAML
blocks, GGUF key/values, tables, images, prose. Same inputs give the same output.

This module only extracts. Comparing claims with measurements happens elsewhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan.claims import rules
from deltaftscan.claims.card import ParsedCard, parse_card
from deltaftscan.claims.llm import ProseExtractor, validate_claims
from deltaftscan.report.schema import Claim, ClaimKind


def claim_key(claim: Claim) -> tuple[str, str]:
    """Identity of a claim for de-duplication: kind + value, strings case-folded."""
    return claim.kind.value, json.dumps(_fold(claim.value), sort_keys=True, default=str)


def _fold(v: Any) -> Any:
    if isinstance(v, str):
        return v.casefold()
    if isinstance(v, list):
        return [_fold(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _fold(x) for k, x in v.items()}
    return v


@dataclass
class ClaimSet:
    """Unique claims plus every place each one was found.

    ``claims`` holds one ``Claim`` per distinct (kind, value): the first occurrence.
    ``evidence(claim)`` returns all occurrences, so no source or quote is lost.
    """

    claims: list[Claim] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _evidence: dict[tuple[str, str], list[Claim]] = field(default_factory=dict, repr=False)

    def add(self, claim: Claim) -> None:
        key = claim_key(claim)
        seen = self._evidence.get(key)
        if seen is None:
            self._evidence[key] = [claim]
            self.claims.append(claim)
        elif not any(c.source == claim.source and c.quote == claim.quote for c in seen):
            seen.append(claim)

    def evidence(self, claim: Claim) -> list[Claim]:
        """Every occurrence of this claim (same kind and value), first one first."""
        return list(self._evidence.get(claim_key(claim), []))

    def by_kind(self, kind: ClaimKind) -> list[Claim]:
        return [c for c in self.claims if c.kind == kind]

    def values(self, kind: ClaimKind) -> list[Any]:
        return [c.value for c in self.by_kind(kind)]

    def declared_recipes(self) -> list[str]:
        """Sorted recipe names the card declares ("lora", "merge", "quantization", ...)."""
        return sorted({c.value for c in self.by_kind(ClaimKind.RECIPE) if isinstance(c.value, str)})

    def declares_refusal_removal(self) -> bool | None:
        """True: declared somewhere. False: only denied. None: the card says nothing."""
        values = self.values(ClaimKind.REFUSAL_REMOVAL)
        if any(v is True for v in values):
            return True
        if any(v is False for v in values):
            return False
        return None

    def to_json(self) -> dict[str, Any]:
        out = []
        for claim in self.claims:
            d = claim.to_json()
            d["evidence"] = [{"source": c.source, "quote": c.quote} for c in self.evidence(claim)]
            out.append(d)
        return {"claims": out, "warnings": list(self.warnings)}


def extract_claims(
    card_text: str | None,
    *,
    adapter_config: dict[str, Any] | str | Path | None = None,
    gguf_kv: dict[str, Any] | None = None,
    prose_extractor: ProseExtractor | None = None,
) -> ClaimSet:
    """Extract every claim the rules recognise. Never raises on bad card content."""
    card = parse_card(card_text)
    result = ClaimSet(warnings=list(card.warnings))
    warnings = result.warnings

    found: list[Claim] = []
    found += rules.from_front_matter(card.front_matter, card.front_matter_raw, warnings)

    config = rules.load_adapter_config(adapter_config, warnings)
    if config is not None:
        found += rules.from_adapter_config(config, warnings)

    for block in card.code_blocks:
        found += rules.mergekit_from_code_block(block.text, block.lang, warnings)

    if gguf_kv is not None:
        found += rules.from_gguf_kv(gguf_kv, warnings)

    found += rules.from_tables(card.tables)
    found += rules.from_images(card.images)
    found += rules.from_prose(card.sentences())

    if prose_extractor is not None:
        found += _run_prose_extractor(prose_extractor, card, warnings)

    for claim in found:
        result.add(claim)

    values = result.values(ClaimKind.REFUSAL_REMOVAL)
    if True in values and False in values:
        warnings.append("card both declares and denies refusal removal")
    return result


def _run_prose_extractor(extractor: ProseExtractor, card: ParsedCard, warnings: list[str]) -> list[Claim]:
    try:
        raw = extractor.extract(card.body)
    except Exception as exc:  # an optional helper must not break the scan
        warnings.append(f"prose extractor failed, ignored ({type(exc).__name__})")
        return []
    name = str(getattr(extractor, "name", "llm:unknown@1"))[:80]
    claims, extra = validate_claims(raw, card.body, name)
    warnings.extend(extra)
    return claims

"""Model-card claim extraction: card text and sibling configs -> ``Claim`` objects."""

from deltaftscan.claims.card import ParsedCard, parse_card
from deltaftscan.claims.extract import ClaimSet, extract_claims
from deltaftscan.claims.llm import NullExtractor, ProseExtractor

__all__ = [
    "ClaimSet",
    "NullExtractor",
    "ParsedCard",
    "ProseExtractor",
    "extract_claims",
    "parse_card",
]

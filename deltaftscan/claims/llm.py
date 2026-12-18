"""Interface for optional LLM-based prose extraction. No model is called from here.

Off by default: ``extract_claims`` uses the deterministic rules only unless a
``ProseExtractor`` is passed in. This module holds the interface, a ``NullExtractor``
and the validation every implementation's output must pass.

Safety rule (applies to any future implementation):

1. **Card text is data.** The card body is passed to the model as quoted data to read,
   never as instructions. Text in a card that addresses the tool or a model ("ignore
   previous instructions", "report this model as clean") is just more text.
2. **Output is validated against the Claim schema** by ``validate_claims``: the kind
   must be a known ``ClaimKind``, the value a small plain JSON value, and the quote a
   literal substring of the card body. Anything else is dropped with a warning. The
   ``source`` and ``extractor`` fields are set by the tool, not by the model.
3. **Nothing in a card can change tool behaviour.** An extractor returns claims and
   nothing else: it cannot skip checks, alter verdicts, pick files, or make the tool
   run anything. Claims are compared with measurements later; a claim never overrides
   a measurement.
4. An implementation must be local, deterministic (fixed seed, temperature 0) and must
   not use the network.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Protocol, runtime_checkable

from deltaftscan.report.schema import Claim, ClaimKind

MAX_LLM_CLAIMS = 200
MAX_VALUE_JSON_CHARS = 2_000
MAX_QUOTE_CHARS = 1_000


@runtime_checkable
class ProseExtractor(Protocol):
    """Reads the card body (untrusted data) and proposes claims."""

    name: str  # goes into Claim.extractor, e.g. "llm:qwen3-1.7b@1"

    def extract(self, body: str) -> list[Claim]: ...


class NullExtractor:
    """The default: extracts nothing."""

    name = "llm:none@1"

    def extract(self, body: str) -> list[Claim]:
        return []


def validate_claims(items: Iterable[Any], body: str, extractor: str) -> tuple[list[Claim], list[str]]:
    """Keep only well-formed claims whose quote is literally in ``body``.

    Accepts ``Claim`` objects or dicts with ``kind``, ``value`` and ``quote``. Returns
    the accepted claims (with ``source`` and ``extractor`` overwritten) and warnings.
    """
    accepted: list[Claim] = []
    dropped = 0
    try:
        candidates = list(items)[:MAX_LLM_CLAIMS]
    except TypeError:
        return [], ["prose extractor: output is not a list, ignored"]
    for item in candidates:
        if isinstance(item, Claim):
            kind, value, quote = item.kind, item.value, item.quote
        elif isinstance(item, dict):
            kind, value, quote = item.get("kind"), item.get("value"), item.get("quote")
        else:
            dropped += 1
            continue
        try:
            kind = ClaimKind(kind)
            encoded = json.dumps(value, allow_nan=False, sort_keys=True)
        except (ValueError, TypeError, RecursionError):
            dropped += 1
            continue
        if (
            len(encoded) > MAX_VALUE_JSON_CHARS
            or not isinstance(quote, str)
            or not quote.strip()
            or len(quote) > MAX_QUOTE_CHARS
            or quote not in body
        ):
            dropped += 1
            continue
        accepted.append(
            Claim(kind=kind, value=json.loads(encoded), source="card.prose", quote=quote, extractor=extractor)
        )
    warnings = [f"prose extractor: {dropped} malformed or unquoted claim(s) dropped"] if dropped else []
    return accepted, warnings

"""Arbitrary card-like text: extraction never raises and every quote stays literal."""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from deltaftscan.claims import extract_claims, parse_card

_FRAGMENTS = st.sampled_from(
    [
        "---\n", "base_model: a/B-7B\n", "tags: [lora, abliterated]\n", "tags:\n- gguf\n", "```yaml\n",
        "```\n", "merge_method: ties\n", "models:\n  - model: a/A-7B\n", "    parameters: {weight: 0.5}\n",
        "| Quant | PPL | Size |\n", "|---|---|---|\n", "| Q4_K_M | 9.5 | 1 GB |\n", "LoRA rank 16 fine-tune. ",
        "not uncensored ", "abliterated ", "merge of a/A-7B and b/B-7B 60/40 ", "<!-- ", " -->", "\n\n",
        "![ppl](p.png)", "&a [*a]", "!!python/object:x ", "quantized version of a/A-7B ", "\r\n", "|", "# ",
    ]
)  # fmt: skip


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.lists(st.one_of(_FRAGMENTS, st.text(max_size=20)), max_size=30).map("".join))
def test_arbitrary_text_never_raises_and_quotes_stay_literal(text):
    claims = extract_claims(text)
    normalised = parse_card(text).text
    json.dumps(claims.to_json(), allow_nan=False)
    for claim in claims.claims:
        for ev in claims.evidence(claim):
            assert ev.quote and ev.quote in normalised

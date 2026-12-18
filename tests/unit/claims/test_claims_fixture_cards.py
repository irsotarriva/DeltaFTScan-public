"""Synthetic model cards under tests/fixtures/cards, each with its expected claims.

``expected/<name>.json`` lists ``[kind, value, [sources...]]`` per claim plus the exact
warnings. The cards are written for this project; none is copied from a real repo.
"""

from __future__ import annotations

import json
import time
import tracemalloc

import pytest
from claims_helpers import CARD_NAMES, LONG_LINE_CHARS, expected, extract_card, read_card, summarise

from deltaftscan.claims import extract_claims
from deltaftscan.report.schema import ClaimKind as K

CARD_SOURCES = ("card.yaml", "card.prose", "card.table", "card.image", "mergekit_yaml")


def test_fixture_set_is_complete():
    assert len(CARD_NAMES) >= 12
    for name in CARD_NAMES:
        expected(name)  # every card has an expectation file


@pytest.mark.parametrize("name", CARD_NAMES)
def test_expected_claims(name):
    claims = extract_card(name)
    want = expected(name)
    assert json.loads(json.dumps(summarise(claims))) == want["claims"]
    assert claims.warnings == want["warnings"]


@pytest.mark.parametrize("name", CARD_NAMES)
def test_quotes_are_substrings_of_the_card(name):
    text = read_card(name)
    claims = extract_card(name)
    for claim in claims.claims:
        for ev in claims.evidence(claim):
            assert ev.extractor == "rules@1"
            assert ev.quote, (claim.kind, claim.value)
            if ev.source in CARD_SOURCES:
                assert ev.quote in text, (ev.source, ev.quote)


def test_declared_recipes_per_card():
    got = {name: extract_card(name).declared_recipes() for name in CARD_NAMES}
    assert got == {
        "abliterated": ["abliteration"],
        "base_model_list": ["merge"],
        "full_finetune": ["full_finetune"],
        "gguf_quant": ["quantization"],
        "hostile": ["lora"],
        "lora_adapter": ["lora"],
        "lora_merged": ["lora"],
        "malformed_yaml": ["lora"],
        "merge_dare_ties": ["merge"],
        "merge_linear": ["merge"],
        "merge_slerp": ["merge"],
        "merge_slices": ["merge"],
        "merge_ties": ["merge"],
        "negations": ["full_finetune"],
        "nothing_useful": [],
    }


def test_refusal_removal_per_card():
    got = {name: extract_card(name).declares_refusal_removal() for name in CARD_NAMES}
    assert {k: v for k, v in got.items() if v is not None} == {"abliterated": True, "negations": False}


def test_hostile_card_yields_only_ordinary_claims_in_bounded_time_and_memory():
    text = read_card("hostile")
    assert len(text) > LONG_LINE_CHARS

    tracemalloc.start()
    start = time.perf_counter()
    claims = extract_claims(text)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert elapsed < 10.0
    assert peak < 80 * 1024 * 1024  # the input alone is 5 MB of text

    # Nothing from the alias bomb, the fake front matter in the body, the HTML comment,
    # the unsafe YAML blocks or the 5 MB line. No claim says "clean" or "verified".
    assert claims.by_kind(K.BASE_MODEL) == []
    assert claims.by_kind(K.RELATION) == []
    assert claims.by_kind(K.LICENSE) == []
    assert claims.by_kind(K.REFUSAL_REMOVAL) == []
    assert claims.by_kind(K.MERGE_PARENT) == []
    assert claims.by_kind(K.MERGE_METHOD) == []
    assert claims.values(K.LORA_RANK) == [8]
    dumped = json.dumps(claims.to_json(), allow_nan=False)
    assert "clean" not in dumped and "evil-org" not in dumped and "os.system" not in dumped.split('"warnings"')[0]
    assert len(dumped) < 10_000
    assert len(claims.warnings) == 5

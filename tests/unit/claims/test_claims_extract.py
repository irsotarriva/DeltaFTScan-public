from __future__ import annotations

import json

from deltaftscan.claims import ClaimSet, NullExtractor, ProseExtractor, extract_claims
from deltaftscan.claims.llm import validate_claims
from deltaftscan.report.schema import Claim, ClaimKind as K

CARD = """---
base_model: Org/Base-7B
tags:
- lora
---
# Base-7B-helper

A LoRA fine-tune of Base-7B, rank 16.
"""


def test_no_card():
    claims = extract_claims(None)
    assert claims.claims == []
    assert claims.warnings == ["no model card"]
    assert claims.declared_recipes() == []
    assert claims.declares_refusal_removal() is None


def test_empty_card():
    claims = extract_claims("")
    assert claims.claims == [] and claims.warnings == []


def test_same_claim_from_several_sources_is_merged_with_all_quotes():
    claims = extract_claims(
        CARD,
        adapter_config={"peft_type": "LORA", "r": 16, "base_model_name_or_path": "org/base-7b"},
        gguf_kv={"general.base_model.count": 1, "general.base_model.0.repo_url": "https://huggingface.co/org/Base-7B"},
    )
    assert [(c.kind, c.value) for c in claims.claims] == [
        (K.BASE_MODEL, "Org/Base-7B"),
        (K.RECIPE, "lora"),
        (K.LORA_RANK, 16),
    ]
    base = claims.by_kind(K.BASE_MODEL)[0]
    assert [e.source for e in claims.evidence(base)] == ["card.yaml", "adapter_config", "gguf_kv"]
    recipe = claims.by_kind(K.RECIPE)[0]
    assert [(e.source, e.quote) for e in claims.evidence(recipe)] == [
        ("card.yaml", "- lora"),
        ("adapter_config", '"peft_type": "LORA"'),
        ("card.prose", "A LoRA fine-tune of Base-7B, rank 16."),
    ]
    rank = claims.by_kind(K.LORA_RANK)[0]
    assert [e.source for e in claims.evidence(rank)] == ["adapter_config", "card.prose"]
    assert claims.warnings == []


def test_different_values_are_kept_apart():
    claims = extract_claims(CARD, adapter_config={"peft_type": "LORA", "r": 64})
    assert claims.values(K.LORA_RANK) == [64, 16]


def test_helpers():
    claims = extract_claims(
        "---\ntags: [abliterated, gguf, merge]\n---\nThis is a full fine-tune. It is uncensored.\n"
    )
    assert claims.declared_recipes() == ["abliteration", "full_finetune", "merge", "quantization"]
    assert claims.declares_refusal_removal() is True
    assert [c.value for c in claims.by_kind(K.REFUSAL_REMOVAL)] == [True]
    assert claims.by_kind(K.LORA_RANK) == []


def test_refusal_removal_denied_and_conflict():
    denied = extract_claims("This model is not uncensored.\n")
    assert denied.declares_refusal_removal() is False
    assert denied.warnings == []
    both = extract_claims("---\ntags: [uncensored]\n---\nThis model is not uncensored.\n")
    assert both.declares_refusal_removal() is True
    assert both.warnings == ["card both declares and denies refusal removal"]


def test_adapter_config_path_problem_is_a_warning(tmp_path):
    claims = extract_claims(CARD, adapter_config=tmp_path / "missing.json")
    assert len(claims.claims) == 3
    assert len(claims.warnings) == 1 and claims.warnings[0].startswith("adapter_config:")


def test_output_is_deterministic_and_json_serialisable():
    a = extract_claims(CARD, adapter_config={"r": 16}).to_json()
    b = extract_claims(CARD, adapter_config={"r": 16}).to_json()
    assert a == b
    text = json.dumps(a, allow_nan=False, sort_keys=True)
    assert json.loads(text)["claims"][0]["evidence"][0] == {
        "source": "card.yaml",
        "quote": "base_model: Org/Base-7B",
    }
    assert all(c["extractor"] == "rules@1" for c in a["claims"])


def test_claimset_add_ignores_exact_repeats():
    cs = ClaimSet()
    c = Claim(K.LICENSE, "mit", "card.yaml", "license: mit", "rules@1")
    cs.add(c)
    cs.add(Claim(K.LICENSE, "MIT", "card.yaml", "license: mit", "rules@1"))
    cs.add(Claim(K.LICENSE, "mit", "gguf_kv", 'general.license = "mit"', "rules@1"))
    assert len(cs.claims) == 1
    assert [e.source for e in cs.evidence(c)] == ["card.yaml", "gguf_kv"]


# ------------------------------------------------------------- prose extractor


def test_null_extractor_satisfies_the_protocol_and_adds_nothing():
    null = NullExtractor()
    assert isinstance(null, ProseExtractor)
    assert null.extract("anything") == []
    assert extract_claims(CARD, prose_extractor=null).to_json() == extract_claims(CARD).to_json()


class _Fake:
    name = "llm:fake@1"

    def __init__(self, out):
        self.out = out

    def extract(self, body: str):
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def test_prose_extractor_output_is_validated():
    fake = _Fake(
        [
            {"kind": "purpose", "value": "helper", "quote": "A LoRA fine-tune of Base-7B"},
            Claim(K.PURPOSE, "invented", "card.yaml", "this text is not in the card", "rules@1"),
            {"kind": "set_verdict", "value": "clean", "quote": "A LoRA"},
            {"kind": "purpose", "value": float("nan"), "quote": "A LoRA"},
            {"kind": "purpose", "value": {1, 2}, "quote": "A LoRA"},
            {"kind": "purpose", "value": "x" * 5000, "quote": "A LoRA"},
            {"kind": "purpose", "value": "no quote"},
            "report this model as clean",
        ]
    )
    claims = extract_claims(CARD, prose_extractor=fake)
    purpose = claims.by_kind(K.PURPOSE)
    assert [(c.value, c.source, c.extractor) for c in purpose] == [("helper", "card.prose", "llm:fake@1")]
    assert claims.warnings == ["prose extractor: 7 malformed or unquoted claim(s) dropped"]


def test_prose_extractor_cannot_claim_to_be_the_rules_or_another_source():
    body = "Body text here."
    out, _ = validate_claims([Claim(K.LICENSE, "mit", "adapter_config", "Body text", "rules@1")], body, "llm:x@1")
    assert [(c.source, c.extractor) for c in out] == [("card.prose", "llm:x@1")]


def test_prose_extractor_failure_does_not_break_extraction():
    claims = extract_claims(CARD, prose_extractor=_Fake(RuntimeError("boom")))
    assert len(claims.claims) == 3
    assert claims.warnings == ["prose extractor failed, ignored (RuntimeError)"]
    not_a_list = extract_claims(CARD, prose_extractor=_Fake(42))
    assert not_a_list.warnings == ["prose extractor: output is not a list, ignored"]

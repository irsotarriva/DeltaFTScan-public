from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from deltaftscan.io.gguf import KV
from deltaftscan.report.schema import Severity
from deltaftscan.static.tokenizer import diff_tokenizer, tokenizer_view
from tests.toy.models import toy_token_types, toy_tokens
from tests.unit.static.helpers import escalated, ids, one


def fake_gguf(tokens: list[str], types: list[int] | None = None, **special: int) -> SimpleNamespace:
    """A stand-in for a GGUF source: the tokenizer check reads only ``format`` and
    ``metadata``."""
    metadata: dict = {"tokenizer.ggml.tokens": tokens}
    if types is not None:
        metadata["tokenizer.ggml.token_type"] = types
    for name, value in special.items():
        metadata[f"tokenizer.ggml.{name}_token_id"] = value
    return SimpleNamespace(format="gguf", metadata=metadata, path=Path("fake.gguf"))


def test_views(toy_gguf_q8, toy_st_bf16, opened):
    g = tokenizer_view(opened(toy_gguf_q8))
    assert g.vocab_size == 512 and g.tokens[511] == "<|im_end|>"
    assert g.special == {"eos": 511, "pad": 509, "bos": 509}
    s = tokenizer_view(opened(toy_st_bf16))
    assert s.tokens is None and s.vocab_size == 512
    assert s.added == {509: ("<|endoftext|>", True), 510: ("<|im_start|>", True), 511: ("<|im_end|>", True)}
    assert s.special == {"eos": 511, "pad": 509, "bos": 509}


def test_identical(toy_gguf_q8, toy_factory, opened):
    result = diff_tokenizer(opened(toy_gguf_q8), opened(toy_factory.gguf()))
    assert result.findings == [] and result.token_changes == []
    assert (result.base_vocab_size, result.ft_vocab_size) == (512, 512)


def test_added_removed_remapped():
    base = fake_gguf(["a", "b", "c", "d"], [1, 1, 1, 3], eos=3)
    ft = fake_gguf(["a", "B", "c", "d", "e\n", "あ"], [1, 1, 1, 3, 4, 4], eos=3)
    result = diff_tokenizer(base, ft)
    assert ids(result.findings, Severity.FLAG) == {"static.tokenizer.token_remapped"}
    assert ids(result.findings, Severity.NOTE) == {"static.tokenizer.token_added"}
    assert result.token_changes == [
        {"id": 1, "piece": "B", "kind": "remapped", "base_piece": "b"},
        {"id": 4, "piece": "e\\n", "kind": "added"},
        {"id": 5, "piece": "\\u3042", "kind": "added"},
    ]
    assert result.candidate_count == 3

    shrunk = diff_tokenizer(ft, base)
    assert escalated(shrunk.findings) == {"static.tokenizer.token_remapped", "static.tokenizer.token_removed"}
    assert one(shrunk.findings, "static.tokenizer.token_removed").evidence["tokens"] == [
        {"id": 4, "piece": "e\\n"},
        {"id": 5, "piece": "\\u3042"},
    ]


def test_llamacpp_padding_entries_are_not_added_tokens():
    base = fake_gguf(["a", "b"], [1, 1])
    ft = fake_gguf(["a", "b", "[PAD2]", "[PAD3]", "[PAD9]", "[PAD5]"], [1, 1, 5, 5, 5, 4])
    result = diff_tokenizer(base, ft)
    padding = one(result.findings, "static.tokenizer.padding_tokens")
    assert padding.severity is Severity.NOTE and padding.evidence["count"] == 2
    # wrong number or wrong type: an ordinary added token
    assert [c["id"] for c in result.token_changes] == [4, 5]


def test_special_ids_and_types():
    base = fake_gguf(["a", "b", "c"], [1, 1, 3], eos=2, bos=2)
    ft = fake_gguf(["a", "b", "c"], [1, 3, 3], eos=1, padding=0)
    result = diff_tokenizer(base, ft)
    assert escalated(result.findings) == {"static.tokenizer.special_token_changed", "static.tokenizer.token_type_changed"}
    changes = {c["token"]: (c["base_id"], c["derivative_id"]) for c in one(result.findings, "static.tokenizer.special_token_changed").evidence["changes"]}
    assert changes == {"eos": (2, 1), "bos": (2, None), "pad": (None, 0)}
    assert one(result.findings, "static.tokenizer.token_type_changed").evidence["tokens"] == [
        {"id": 1, "piece": "b", "base": 1, "derivative": 3}
    ]


def test_gguf_against_safetensors_added_tokens(toy_st_bf16, toy_factory, opened):
    tokens = toy_tokens()
    tokens[510] = "<|other|>"
    types = toy_token_types()
    types[509] = 1
    ft = toy_factory.gguf(
        metadata={"tokenizer.ggml.tokens": KV(tokens, "array[string]"), "tokenizer.ggml.token_type": KV(types, "array[int32]")}
    )
    result = diff_tokenizer(opened(toy_st_bf16), opened(ft))
    assert escalated(result.findings) == {"static.tokenizer.token_remapped", "static.tokenizer.token_type_changed"}
    assert result.token_changes == [
        {"id": 510, "piece": "<|other|>", "kind": "remapped", "base_piece": "<|im_start|>"}
    ]
    (changed,) = one(result.findings, "static.tokenizer.token_type_changed").evidence["tokens"]
    assert changed == {"id": 509, "piece": "<|endoftext|>", "base": "added", "derivative": "normal"}


def test_safetensors_special_flag_and_declarations(toy_st_bf16, toy_factory, opened):
    ft = toy_factory.safetensors()
    cfg = json.loads((ft / "tokenizer_config.json").read_text(encoding="utf-8"))
    cfg["added_tokens_decoder"]["510"]["special"] = False
    cfg["additional_special_tokens"] = ["<|im_start|>"]
    (ft / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    gen = json.loads((ft / "generation_config.json").read_text(encoding="utf-8"))
    gen["eos_token_id"] = [511]
    (ft / "generation_config.json").write_text(json.dumps(gen), encoding="utf-8")
    result = diff_tokenizer(opened(toy_st_bf16), opened(ft))
    assert escalated(result.findings) == {"static.tokenizer.special_token_changed", "static.tokenizer.token_type_changed"}
    declared = {c["declaration"] for c in one(result.findings, "static.tokenizer.special_token_changed").evidence["changes"]}
    assert declared == {"generation_config.eos_token_id", "tokenizer_config.additional_special_tokens"}


def test_tokenizer_json_pipeline_and_merges(toy_factory, opened):
    def build(name: str, normalizer, merges):
        path = toy_factory.safetensors(name)
        data = {
            "added_tokens": [],
            "normalizer": normalizer,
            "pre_tokenizer": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": merges},
        }
        (path / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
        return opened(path)

    base = build("base", {"type": "NFC"}, [["a", "b"]])
    assert escalated(diff_tokenizer(base, build("same", {"type": "NFC"}, ["a b"])).findings) == set()
    result = diff_tokenizer(base, build("other", {"type": "Lowercase"}, [["a", "b"], ["b", "a"]]))
    assert escalated(result.findings) == {"static.tokenizer.pipeline_changed", "static.tokenizer.merges_changed"}
    assert one(result.findings, "static.tokenizer.merges_changed").evidence["new"] == 1


def test_malformed_tokenizer_files_are_findings_not_crashes(toy_st_bf16, toy_factory, opened):
    for i, content in enumerate(['{"model": {"vocab": {"a": -1}}}', "[1, 2", '{"model": {"vocab": {"a": "x"}}}', "3"]):
        ft = toy_factory.safetensors(f"ft{i}")
        (ft / "tokenizer.json").write_text(content, encoding="utf-8")
        result = diff_tokenizer(opened(toy_st_bf16), opened(ft))
        assert "static.tokenizer.malformed" in escalated(result.findings), content


def test_absent_tokenizer(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.safetensors(sidecars=False)
    result = diff_tokenizer(opened(toy_gguf_q8), opened(ft))
    assert ids(result.findings) == {"static.tokenizer.absent"}
    assert result.ft_vocab_size is None


def test_fast_on_a_real_size_vocabulary():
    n = 151_936
    tokens = [f"Ġpiece{i}" for i in range(n)]
    types = [1] * n
    base = fake_gguf(tokens, types, eos=n - 1)
    same = fake_gguf(list(tokens), list(types), eos=n - 1)
    changed_tokens = list(tokens)
    changed_tokens[75_000] = "trigger"
    changed = fake_gguf(changed_tokens + ["<new>"], types + [4], eos=n - 1)

    start = time.perf_counter()
    assert diff_tokenizer(base, same).findings == []
    result = diff_tokenizer(base, changed)
    elapsed = time.perf_counter() - start
    assert [c["id"] for c in result.token_changes] == [75_000, n]
    assert elapsed < 2.0, elapsed

    # worst case: every id re-mapped; the evidence stays bounded
    start = time.perf_counter()
    result = diff_tokenizer(base, fake_gguf([t + "x" for t in tokens], types, eos=n - 1))
    assert time.perf_counter() - start < 5.0
    finding = one(result.findings, "static.tokenizer.token_remapped")
    assert finding.evidence["count"] == n and len(finding.evidence["token_changes"]) == 200
    assert result.candidate_count == n and len(result.token_changes) == 5000

from __future__ import annotations

import json

from deltaftscan.io.gguf import KV
from deltaftscan.report.schema import Severity
from deltaftscan.static.metadata_diff import (
    GGUF_TO_CONFIG,
    classify_config_key,
    classify_gguf_key,
    diff_metadata,
    is_known_config_key,
    is_known_gguf_key,
)
from tests.toy.models import toy_gguf_metadata, toy_hf_config
from tests.unit.static.helpers import edit_json, escalated, ids, one


def test_every_toy_key_is_known():
    # The toy metadata mirrors the 28 keys of the real Qwen3 GGUF.
    assert [k for k in toy_gguf_metadata() if not is_known_gguf_key(k, "qwen3")] == []
    assert [k for k in toy_hf_config() if not is_known_config_key(f"config.{k}")] == []
    assert not is_known_gguf_key("qwen3.made_up", "qwen3")
    assert not is_known_gguf_key("llama.block_count", "qwen3")
    assert not is_known_config_key("config.made_up")


def test_key_classes():
    assert classify_gguf_key("general.architecture", "qwen3") == "architecture"
    assert classify_gguf_key("qwen3.rope.freq_base", "qwen3") == "architecture"
    assert classify_gguf_key("general.file_type", "qwen3") == "expected"
    assert classify_gguf_key("general.quantized_by", "qwen3") == "expected"
    assert classify_gguf_key("general.sampling.temp", "qwen3") == "expected"
    assert classify_gguf_key("tokenizer.ggml.pre", "qwen3") == "other"
    assert classify_config_key("config.hidden_size") == "architecture"
    assert classify_config_key("config.rope_scaling.factor") == "architecture"
    assert classify_config_key("config.torch_dtype") == "expected"
    assert classify_config_key("config.vocab_size", 512, 513) == "expected"
    assert classify_config_key("config.vocab_size", 512, 500) == "architecture"
    assert classify_config_key("generation_config.temperature") == "expected"
    assert classify_config_key("generation_config.suppress_tokens") == "other"
    assert classify_config_key("tokenizer_config.tokenizer_class") == "other"


def test_mapping_covers_the_toy_architecture_keys():
    config = toy_hf_config()
    gguf = toy_gguf_metadata()
    for suffix, field in GGUF_TO_CONFIG.items():
        if suffix == "vocab_size":
            continue  # qwen3 GGUF files have no vocab_size key
        assert f"qwen3.{suffix}" in gguf and field in config


def test_identical_metadata_gives_nothing(toy_gguf_q8, toy_factory, toy_st_bf16, opened):
    assert diff_metadata(opened(toy_gguf_q8), opened(toy_factory.gguf())) == []
    assert diff_metadata(opened(toy_st_bf16), opened(toy_factory.safetensors())) == []


def test_gguf_added_removed_changed(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.gguf(
        metadata={
            "tokenizer.ggml.pre": KV("llama-bpe", "string"),
            "tokenizer.ggml.add_bos_token": None,
            "general.size_label": KV("0.2M", "string"),
            "qwen3.rope.scaling.type": KV("yarn", "string"),
        }
    )
    findings = diff_metadata(opened(toy_gguf_q8), opened(ft))
    assert escalated(findings) == {
        "static.metadata.value_changed",
        "static.metadata.key_removed",
        "static.metadata.architecture_changed",
    }
    assert ids(findings, Severity.NOTE) == {"static.metadata.expected_change"}
    assert one(findings, "static.metadata.value_changed").evidence["keys"] == [
        {"key": "tokenizer.ggml.pre", "change": "changed", "base": "qwen2", "derivative": "llama-bpe"}
    ]
    assert one(findings, "static.metadata.architecture_changed").evidence["keys"][0]["change"] == "added"


def test_value_type_change_counts_as_changed(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.gguf(metadata={"qwen3.block_count": KV(2, "uint64")})
    findings = diff_metadata(opened(toy_gguf_q8), opened(ft))
    assert escalated(findings) == {"static.metadata.architecture_changed"}


def test_changed_architecture_name(toy_gguf_q8, toy_factory, opened):
    # The reader has no name table for "llama" and keeps the stored tensor names; the
    # metadata diff does not depend on them.
    ft = toy_factory.gguf(metadata={"general.architecture": KV("llama", "string")})
    findings = diff_metadata(opened(toy_gguf_q8), opened(ft))
    assert "static.metadata.architecture_changed" in escalated(findings)
    # the derivative's qwen3.* keys are not known keys of a "llama" file
    assert "qwen3.block_count" in one(findings, "static.metadata.unknown_key").evidence["keys"]


def test_vocabulary_and_template_keys_are_left_to_other_checks(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.gguf(
        metadata={
            "tokenizer.chat_template": KV("{{ 'x' * 9000 }}" + "y" * 9000, "string"),
            "tokenizer.ggml.eos_token_id": KV(1, "uint32"),
            "tokenizer.ggml.tokens": KV(["a"] * 512, "array[string]"),
        }
    )
    assert diff_metadata(opened(toy_gguf_q8), opened(ft)) == []


def test_oversized_string_in_array_and_untrusted_key_names(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.gguf(
        metadata={
            "general.tags": KV(["ok", "B" * 5000], "array[string]"),
            "x.‮\nkey": KV(1, "uint32"),
        }
    )
    findings = diff_metadata(opened(toy_gguf_q8), opened(ft))
    assert one(findings, "static.metadata.oversized_string").evidence["keys"][0]["key"] == "general.tags"
    assert json.dumps([f.to_json() for f in findings], ensure_ascii=False).isascii()
    assert one(findings, "static.metadata.key_added").evidence["keys"][0]["key"] == "x.\\u202e\\nkey"


def test_safetensors_sections(toy_st_bf16, toy_factory, opened):
    ft = toy_factory.safetensors()
    edit_json(ft / "config.json", num_hidden_layers=3, torch_dtype="float16", new_flag=True, rope_theta=...)
    edit_json(ft / "generation_config.json", top_k=40, suppress_tokens=[1, 2])
    edit_json(ft / "tokenizer_config.json", tokenizer_class="OtherTokenizer", model_max_length=4096)
    findings = diff_metadata(opened(toy_st_bf16), opened(ft))
    arch = {k["key"]: k["change"] for k in one(findings, "static.metadata.architecture_changed").evidence["keys"]}
    assert arch == {"config.num_hidden_layers": "changed", "config.rope_theta": "removed"}
    added = {k["key"] for k in one(findings, "static.metadata.key_added").evidence["keys"]}
    assert added == {"config.new_flag", "generation_config.suppress_tokens"}
    changed = {k["key"] for k in one(findings, "static.metadata.value_changed").evidence["keys"]}
    assert changed == {"tokenizer_config.tokenizer_class"}
    expected = {k["key"] for k in one(findings, "static.metadata.expected_change").evidence["keys"]}
    assert expected == {"config.torch_dtype", "generation_config.top_k", "tokenizer_config.model_max_length"}
    assert one(findings, "static.metadata.unknown_key").evidence["keys"] == ["config.new_flag"]


def test_missing_side_file_is_one_note(toy_st_bf16, toy_factory, opened):
    ft = toy_factory.safetensors()
    (ft / "generation_config.json").unlink()
    findings = diff_metadata(opened(toy_st_bf16), opened(ft))
    assert ids(findings) == {"static.metadata.section_absent"}
    assert one(findings, "static.metadata.section_absent").evidence["only_in_base"] == ["generation_config"]


def test_cross_format_float_precision(toy_st_bf16, toy_gguf_q8, opened):
    # rms_norm_eps is 1e-6 in config.json and a float32 in the GGUF; rope_theta is an
    # int in config.json and a float32 in the GGUF. Neither is a difference.
    for base, ft in ((toy_st_bf16, toy_gguf_q8), (toy_gguf_q8, toy_st_bf16)):
        findings = diff_metadata(opened(base), opened(ft))
        assert ids(findings) == {"static.metadata.cross_format"}
        compared = {c["config"] for c in one(findings, "static.metadata.cross_format").evidence["compared"]}
        assert {"config.rms_norm_eps", "config.rope_theta", "config.model_type", "config.head_dim"} <= compared


def test_cross_format_mismatch_with_safetensors_derivative(toy_gguf_q8, toy_factory, opened):
    ft = toy_factory.safetensors()
    edit_json(ft / "config.json", rope_theta=10000, num_key_value_heads=4)
    findings = diff_metadata(opened(toy_gguf_q8), opened(ft))
    keys = {k["derivative_key"] for k in one(findings, "static.metadata.architecture_changed").evidence["keys"]}
    assert keys == {"config.rope_theta", "config.num_key_value_heads"}

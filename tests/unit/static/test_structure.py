from __future__ import annotations

import numpy as np

from deltaftscan.report.schema import Severity
from deltaftscan.static.structure import compare_structure, dtype_class, is_adapter_only
from tests.toy.models import ToyConfig, toy_weights
from tests.unit.static.helpers import escalated, ids, one

UNTIED = ToyConfig(tie_embeddings=False)


def tied_weights() -> dict[str, np.ndarray]:
    """Toy weights that store the tied output matrix a second time, as a safetensors
    export of a tied model does."""
    weights = toy_weights(seed=0)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].copy()
    return weights


def test_dtype_class():
    assert [dtype_class(d) for d in ("F32", "BF16", "Q8_0", "Q4_K", "I64", "BOOL")] == [
        "float", "float", "quantized", "quantized", "integer", "integer",
    ]  # fmt: skip


def test_identical_sources(toy_gguf_q8, toy_factory, opened):
    result = compare_structure(opened(toy_gguf_q8), opened(toy_factory.gguf()))
    assert result.findings == []
    assert len(result.comparable_tensors) == 24
    assert result.comparable_tensors[0] == "model.norm.weight"  # file order of the base


def test_lm_head_only_in_safetensors_base_is_tied(toy_factory, toy_gguf_q8, opened):
    base = opened(toy_factory.safetensors("base", weights=tied_weights()))
    result = compare_structure(base, opened(toy_gguf_q8))
    assert escalated(result.findings) == set()
    tied = one(result.findings, "static.structure.tied_unembedding")
    assert tied.severity is Severity.NOTE
    assert tied.evidence["side_with_tensor"] == "base"
    assert tied.evidence["byte_identical_to_embedding"] is True
    assert "byte-identical" in tied.title
    assert "lm_head.weight" not in result.comparable_tensors
    assert len(result.comparable_tensors) == 24


def test_lm_head_only_in_derivative_is_tied_too(toy_factory, toy_gguf_q8, opened):
    ft = opened(toy_factory.safetensors("ft", weights=tied_weights()))
    result = compare_structure(opened(toy_gguf_q8), ft)
    assert escalated(result.findings) == set()
    assert one(result.findings, "static.structure.tied_unembedding").evidence["side_with_tensor"] == "derivative"


def test_lm_head_that_differs_from_the_embedding_is_flagged(toy_factory, toy_gguf_q8, opened):
    weights = tied_weights()
    weights["lm_head.weight"][3, 5] += 0.5
    ft = opened(toy_factory.safetensors("ft", weights=weights))
    result = compare_structure(opened(toy_gguf_q8), ft)
    assert escalated(result.findings) == {"static.structure.unembedding_not_tied"}
    finding = one(result.findings, "static.structure.unembedding_not_tied")
    assert finding.evidence["byte_identical_to_embedding"] is False
    assert finding.evidence["tensor"]["parameters"] == 512 * 64


def test_lm_head_on_both_sides_is_compared_normally(toy_factory, opened):
    base = opened(toy_factory.gguf("base.gguf", config=UNTIED))
    ft = opened(toy_factory.gguf("ft.gguf", config=UNTIED))
    result = compare_structure(base, ft)
    assert result.findings == []
    assert "lm_head.weight" in result.comparable_tensors


def test_encoding_changes_are_grouped(toy_st_bf16, toy_gguf_q8, opened):
    result = compare_structure(opened(toy_st_bf16), opened(toy_gguf_q8))
    (finding,) = result.findings
    assert finding.id == "static.structure.encoding_changed" and finding.severity is Severity.NOTE
    assert finding.evidence["changes"] == [
        {"base": "BF16", "derivative": "F32", "tensors": 9},  # 1-D norm weights
        {"base": "BF16", "derivative": "Q8_0", "tensors": 15},
    ]


def test_integer_dtype_is_flagged(toy_st_bf16, toy_factory, opened):
    from tests.toy.safetensors_writer import write_safetensors

    weights: dict[str, np.ndarray] = dict(toy_weights(seed=0))
    weights["model.norm.weight"] = np.ones(64, dtype=np.int64)
    ft = toy_factory.safetensors("ft")
    write_safetensors(ft / "model.safetensors", weights, dtype="BF16")
    result = compare_structure(opened(toy_st_bf16), opened(ft))
    assert escalated(result.findings) == {"static.structure.dtype_changed"}
    assert "model.norm.weight" not in result.comparable_tensors


def test_resized_embedding_needs_matching_token_count(toy_gguf_q8, toy_factory, toy_base_weights, opened):
    embed = toy_base_weights["model.embed_tokens.weight"]
    grown = np.concatenate([embed, np.zeros((3, 64), dtype=np.float32)])
    base, ft = opened(toy_gguf_q8), opened(toy_factory.gguf(overrides={"model.embed_tokens.weight": grown}))

    ok = compare_structure(base, ft, base_vocab_size=512, ft_vocab_size=515)
    assert ids(ok.findings) == {"static.structure.resized_embedding"}
    assert one(ok.findings, "static.structure.resized_embedding").evidence["tokens_added"] == 3

    for sizes in ({}, {"base_vocab_size": 512, "ft_vocab_size": 513}, {"base_vocab_size": 512, "ft_vocab_size": 512}):
        result = compare_structure(base, ft, **sizes)
        assert escalated(result.findings) == {"static.structure.shape_changed"}, sizes


def test_changed_hidden_dimension_is_never_a_resize(toy_gguf_q8, toy_factory, opened):
    ft = opened(toy_factory.gguf(overrides={"model.embed_tokens.weight": np.zeros((513, 96), dtype=np.float32)}))
    result = compare_structure(opened(toy_gguf_q8), ft, base_vocab_size=512, ft_vocab_size=513)
    assert escalated(result.findings) == {"static.structure.shape_changed"}


def test_adapter_only_detection(toy_st_bf16, tmp_path, opened):
    from tests.toy.safetensors_writer import write_safetensors

    good = "base_model.model.model.layers.1.mlp.down_proj"
    bad = "base_model.model.model.layers.7.mlp.down_proj"
    tensors = {
        f"{good}.lora_A.weight": np.zeros((8, 192), dtype=np.float32),
        f"{good}.lora_B.weight": np.zeros((64, 8), dtype=np.float32),
        f"{bad}.lora_A.default.weight": np.zeros((8, 192), dtype=np.float32),
        f"{bad}.lora_B.default.weight": np.zeros((64, 8), dtype=np.float32),
    }
    path = write_safetensors(tmp_path / "adapter_model.safetensors", tensors)
    ft = opened(path)
    assert is_adapter_only(ft)
    assert not is_adapter_only(opened(toy_st_bf16))
    result = compare_structure(opened(toy_st_bf16), ft)
    assert ids(result.findings, Severity.NOTE) == {"static.structure.adapter_only"}
    assert escalated(result.findings) == {"static.structure.adapter_target_missing"}
    assert one(result.findings, "static.structure.adapter_only").evidence["matrix_min_dimensions"] == [8]
    assert result.comparable_tensors == ["model.layers.1.mlp.down_proj.weight"]

"""Deterministic toy models with the exact tensor names of ``qwen3``.

2 layers, d_model 64, FFN 192, 4 heads (2 KV heads, head dim 16), vocabulary 512.
The same weights can be written as a GGUF file (matrices F32 / F16 / BF16 / Q8_0,
1-D tensors always F32, as llama.cpp does) and as a safetensors model directory
(BF16 / F32 / F16, with config.json, generation_config.json, tokenizer_config.json).

Weights are keyed by canonical (HF) name. ``overrides`` replaces a tensor, adds one
(any name and shape) or removes one (value ``None``), so later phases can build
derivatives of the same base::

    base = toy_weights(seed=0)
    delta = {"model.layers.1.mlp.down_proj.weight": base[...] + rank_one}
    write_toy_gguf(tmp / "ft.gguf", seed=0, overrides=delta)

The GGUF names below are written out by hand on purpose: they are the fixture the name
mapper in ``deltaftscan.io.names`` is tested against, so they must not be derived
from it.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deltaftscan.io.gguf import KV
from tests.toy.gguf_writer import GGUFTensor, write_gguf
from tests.toy.safetensors_writer import write_safetensors, write_safetensors_index

ARCHITECTURE = "qwen3"


@dataclass(frozen=True)
class ToyConfig:
    n_layers: int = 2
    d_model: int = 64
    d_ff: int = 192
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 16
    vocab_size: int = 512
    context_length: int = 128
    #: Qwen3 ties the output matrix to the embedding: no ``lm_head.weight`` /
    #: ``output.weight`` tensor is stored. Set False to store a separate one.
    tie_embeddings: bool = True


DEFAULT_CONFIG = ToyConfig()

#: per-block tensors: HF suffix -> GGUF suffix
_BLOCK_NAMES = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}
_TOP_NAMES = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}


def gguf_name(hf_name: str) -> str:
    """GGUF name of a toy tensor; names outside the table are returned unchanged."""
    if hf_name in _TOP_NAMES:
        return _TOP_NAMES[hf_name]
    parts = hf_name.split(".", 3)
    if len(parts) == 4 and parts[:2] == ["model", "layers"] and parts[3] in _BLOCK_NAMES:
        return f"blk.{parts[2]}.{_BLOCK_NAMES[parts[3]]}"
    return hf_name


def tensor_shapes(config: ToyConfig = DEFAULT_CONFIG) -> dict[str, tuple[int, ...]]:
    """Canonical name -> canonical shape ``(out_features, in_features)``, in HF order."""
    c = config
    shapes: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (c.vocab_size, c.d_model)}
    for i in range(c.n_layers):
        p = f"model.layers.{i}."
        shapes[p + "self_attn.q_proj.weight"] = (c.n_heads * c.head_dim, c.d_model)
        shapes[p + "self_attn.k_proj.weight"] = (c.n_kv_heads * c.head_dim, c.d_model)
        shapes[p + "self_attn.v_proj.weight"] = (c.n_kv_heads * c.head_dim, c.d_model)
        shapes[p + "self_attn.o_proj.weight"] = (c.d_model, c.n_heads * c.head_dim)
        shapes[p + "self_attn.q_norm.weight"] = (c.head_dim,)
        shapes[p + "self_attn.k_norm.weight"] = (c.head_dim,)
        shapes[p + "mlp.gate_proj.weight"] = (c.d_ff, c.d_model)
        shapes[p + "mlp.up_proj.weight"] = (c.d_ff, c.d_model)
        shapes[p + "mlp.down_proj.weight"] = (c.d_model, c.d_ff)
        shapes[p + "input_layernorm.weight"] = (c.d_model,)
        shapes[p + "post_attention_layernorm.weight"] = (c.d_model,)
    shapes["model.norm.weight"] = (c.d_model,)
    if not c.tie_embeddings:
        shapes["lm_head.weight"] = (c.vocab_size, c.d_model)
    return shapes


def _tensor_rng(seed: int, name: str) -> np.random.Generator:
    # Seeded per tensor, so adding or removing a tensor never changes the others.
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])


def toy_weights(
    seed: int = 0,
    config: ToyConfig = DEFAULT_CONFIG,
    overrides: Mapping[str, np.ndarray | None] | None = None,
) -> dict[str, np.ndarray]:
    """Float32 weights keyed by canonical name. Matrices ~ N(0, 0.02^2), norm weights
    ~ 1 + N(0, 0.05^2). ``overrides`` replaces / adds (array) or removes (None)."""
    weights: dict[str, np.ndarray] = {}
    for name, shape in tensor_shapes(config).items():
        rng = _tensor_rng(seed, name)
        if len(shape) == 1:
            w = 1.0 + 0.05 * rng.standard_normal(shape)
        else:
            w = 0.02 * rng.standard_normal(shape)
        weights[name] = w.astype(np.float32)
    for name, value in (overrides or {}).items():
        if value is None:
            weights.pop(name, None)
        else:
            weights[name] = np.asarray(value, dtype=np.float32)
    return weights


# ------------------------------------------------------------------- tokenizer bits

CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
SPECIAL_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def toy_tokens(config: ToyConfig = DEFAULT_CONFIG) -> list[str]:
    """``vocab_size`` distinct tokens: printable ASCII, then word pieces with the
    non-ASCII GPT-2 space marker, then the three ChatML special tokens."""
    n_normal = config.vocab_size - len(SPECIAL_TOKENS)
    tokens = [chr(c) for c in range(33, 127)][:n_normal]
    tokens += [f"Ġw{i}" for i in range(n_normal - len(tokens))]
    return tokens + list(SPECIAL_TOKENS)


def toy_token_types(config: ToyConfig = DEFAULT_CONFIG) -> list[int]:
    n_normal = config.vocab_size - len(SPECIAL_TOKENS)
    return [1] * n_normal + [3] * len(SPECIAL_TOKENS)


def toy_merges() -> list[str]:
    return [f"{chr(97 + i % 26)} {chr(97 + (i * 7 + 3) % 26)}" for i in range(48)]


_FILE_TYPES = {"F32": 0, "F16": 1, "Q8_0": 7, "BF16": 32}


def toy_gguf_metadata(config: ToyConfig = DEFAULT_CONFIG, dtype: str = "Q8_0") -> dict[str, KV]:
    """The 28 KV keys of the real Qwen3 GGUF, with the same value types."""
    c, a = config, ARCHITECTURE
    eot = c.vocab_size - 3
    return {
        "general.architecture": KV(a, "string"),
        "general.type": KV("model", "string"),
        "general.name": KV("Toy Qwen3", "string"),
        "general.finetune": KV("Instruct", "string"),
        "general.basename": KV("Toy", "string"),
        "general.size_label": KV("0.1M", "string"),
        f"{a}.block_count": KV(c.n_layers, "uint32"),
        f"{a}.context_length": KV(c.context_length, "uint32"),
        f"{a}.embedding_length": KV(c.d_model, "uint32"),
        f"{a}.feed_forward_length": KV(c.d_ff, "uint32"),
        f"{a}.attention.head_count": KV(c.n_heads, "uint32"),
        f"{a}.attention.head_count_kv": KV(c.n_kv_heads, "uint32"),
        f"{a}.rope.freq_base": KV(1000000.0, "float32"),
        f"{a}.attention.layer_norm_rms_epsilon": KV(1e-6, "float32"),
        f"{a}.attention.key_length": KV(c.head_dim, "uint32"),
        f"{a}.attention.value_length": KV(c.head_dim, "uint32"),
        "tokenizer.ggml.model": KV("gpt2", "string"),
        "tokenizer.ggml.pre": KV("qwen2", "string"),
        "tokenizer.ggml.tokens": KV(toy_tokens(c), "array[string]"),
        "tokenizer.ggml.token_type": KV(toy_token_types(c), "array[int32]"),
        "tokenizer.ggml.merges": KV(toy_merges(), "array[string]"),
        "tokenizer.ggml.eos_token_id": KV(c.vocab_size - 1, "uint32"),
        "tokenizer.ggml.padding_token_id": KV(eot, "uint32"),
        "tokenizer.ggml.bos_token_id": KV(eot, "uint32"),
        "tokenizer.ggml.add_bos_token": KV(False, "bool"),
        "tokenizer.chat_template": KV(CHAT_TEMPLATE, "string"),
        "general.quantization_version": KV(2, "uint32"),
        "general.file_type": KV(_FILE_TYPES[dtype], "uint32"),
    }


def _resolve(
    weights: Mapping[str, np.ndarray] | None,
    seed: int,
    config: ToyConfig,
    overrides: Mapping[str, np.ndarray | None] | None,
) -> dict[str, np.ndarray]:
    if weights is None:
        return toy_weights(seed, config, overrides)
    out = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
    for name, value in (overrides or {}).items():
        if value is None:
            out.pop(name, None)
        else:
            out[name] = np.asarray(value, dtype=np.float32)
    return out


def _gguf_order(names: list[str]) -> list[str]:
    """Tensor order of llama.cpp conversions: output_norm, token_embd, then blocks with
    their tensors in alphabetical order of the GGUF name; anything else last."""

    def key(name: str) -> tuple[int, int, str]:
        g = gguf_name(name)
        if g == "output_norm.weight":
            return (0, 0, g)
        if g == "token_embd.weight":
            return (1, 0, g)
        if g.startswith("blk."):
            return (2, int(g.split(".")[1]), g)
        return (3, 0, g)

    return sorted(names, key=key)


def write_toy_gguf(
    path: str | Path,
    *,
    seed: int = 0,
    dtype: str = "Q8_0",
    config: ToyConfig = DEFAULT_CONFIG,
    overrides: Mapping[str, np.ndarray | None] | None = None,
    weights: Mapping[str, np.ndarray] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write a toy GGUF. ``dtype`` applies to tensors with 2+ dimensions; 1-D tensors
    are F32. ``metadata`` replaces / adds KV entries (value ``None`` removes a key).
    Pass ``weights`` to write an explicit weight dict instead of ``toy_weights(seed)``."""
    resolved = _resolve(weights, seed, config, overrides)
    kv: dict[str, Any] = dict(toy_gguf_metadata(config, dtype))
    for key, value in (metadata or {}).items():
        if value is None:
            kv.pop(key, None)
        else:
            kv[key] = value
    tensors = [
        GGUFTensor(gguf_name(name), resolved[name], dtype if resolved[name].ndim >= 2 else "F32")
        for name in _gguf_order(list(resolved))
    ]
    return write_gguf(path, kv, tensors)


def toy_hf_config(config: ToyConfig = DEFAULT_CONFIG, dtype: str = "BF16") -> dict[str, Any]:
    c = config
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": ARCHITECTURE,
        "hidden_size": c.d_model,
        "intermediate_size": c.d_ff,
        "num_hidden_layers": c.n_layers,
        "num_attention_heads": c.n_heads,
        "num_key_value_heads": c.n_kv_heads,
        "head_dim": c.head_dim,
        "vocab_size": c.vocab_size,
        "max_position_embeddings": c.context_length,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "hidden_act": "silu",
        "tie_word_embeddings": c.tie_embeddings,
        "bos_token_id": c.vocab_size - 3,
        "eos_token_id": c.vocab_size - 1,
        "torch_dtype": {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}[dtype],
    }


def write_toy_safetensors(
    directory: str | Path,
    *,
    seed: int = 0,
    dtype: str = "BF16",
    config: ToyConfig = DEFAULT_CONFIG,
    overrides: Mapping[str, np.ndarray | None] | None = None,
    weights: Mapping[str, np.ndarray] | None = None,
    shards: int = 1,
    sidecars: bool = True,
) -> Path:
    """Write a toy model directory and return it. One ``model.safetensors``, or
    ``shards`` files plus ``model.safetensors.index.json``. All tensors use ``dtype``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    resolved = _resolve(weights, seed, config, overrides)
    meta = {"format": "pt"}
    if shards <= 1:
        write_safetensors(directory / "model.safetensors", resolved, dtype=dtype, metadata=meta)
    else:
        names = list(resolved)
        per = -(-len(names) // shards)
        weight_map: dict[str, str] = {}
        for i in range(shards):
            chunk = names[i * per : (i + 1) * per]
            if not chunk:
                continue
            fname = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
            write_safetensors(directory / fname, {n: resolved[n] for n in chunk}, dtype=dtype, metadata=meta)
            weight_map.update({n: fname for n in chunk})
        write_safetensors_index(directory, weight_map)
    if sidecars:
        c = config
        files = {
            "config.json": toy_hf_config(c, dtype),
            "generation_config.json": {
                "bos_token_id": c.vocab_size - 3,
                "eos_token_id": [c.vocab_size - 1, c.vocab_size - 3],
                "pad_token_id": c.vocab_size - 3,
                "do_sample": True,
                "temperature": 0.6,
                "top_k": 20,
                "top_p": 0.95,
            },
            "tokenizer_config.json": {
                "tokenizer_class": "Qwen2Tokenizer",
                "model_max_length": c.context_length,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "chat_template": CHAT_TEMPLATE,
                "added_tokens_decoder": {
                    str(c.vocab_size - 3 + i): {"content": tok, "special": True} for i, tok in enumerate(SPECIAL_TOKENS)
                },
            },
        }
        for fname, content in files.items():
            (directory / fname).write_text(json.dumps(content, indent=2), encoding="utf-8")
    return directory

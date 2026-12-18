"""Canonical tensor names per architecture.

Canonical names are the Hugging Face names. Each architecture has one table mapping
GGUF names to HF names with a role. The qwen3 table was checked against gguf-py's
``tensor_mapping.TensorNameMap`` (see ``tests/unit/test_names.py``).

An unknown architecture or an unknown tensor name is not an error: the stored name is
kept, the role is ``OTHER`` and ``known`` is False, so the caller can add a warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from deltaftscan.io.source import Role


@dataclass(frozen=True)
class NameMapping:
    #: canonical (HF) name, or the stored name when unknown
    name: str
    role: Role
    layer: int | None
    #: False when the architecture or the tensor name is not in the table
    known: bool


@dataclass(frozen=True)
class ArchSpec:
    """Name table of one architecture.

    ``top`` maps whole names, ``block`` maps the part after the per-layer prefix.
    """

    gguf_block_prefix: str
    hf_block_prefix: str
    #: gguf name -> (hf name, role)
    top: dict[str, tuple[str, Role]]
    #: gguf suffix -> (hf suffix, role)
    block: dict[str, tuple[str, Role]]
    _top_hf: dict[str, tuple[str, Role]] = field(init=False, repr=False, compare=False)
    _block_hf: dict[str, tuple[str, Role]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_top_hf", {hf: (g, r) for g, (hf, r) in self.top.items()})
        object.__setattr__(self, "_block_hf", {hf: (g, r) for g, (hf, r) in self.block.items()})


_QWEN3 = ArchSpec(
    gguf_block_prefix="blk",
    hf_block_prefix="model.layers",
    top={
        "token_embd.weight": ("model.embed_tokens.weight", Role.EMBED),
        "output_norm.weight": ("model.norm.weight", Role.NORM),
        "output.weight": ("lm_head.weight", Role.UNEMBED),
    },
    block={
        "attn_q.weight": ("self_attn.q_proj.weight", Role.ATTN_Q),
        "attn_k.weight": ("self_attn.k_proj.weight", Role.ATTN_K),
        "attn_v.weight": ("self_attn.v_proj.weight", Role.ATTN_V),
        "attn_output.weight": ("self_attn.o_proj.weight", Role.ATTN_O),
        "attn_q_norm.weight": ("self_attn.q_norm.weight", Role.NORM),
        "attn_k_norm.weight": ("self_attn.k_norm.weight", Role.NORM),
        "attn_norm.weight": ("input_layernorm.weight", Role.NORM),
        "ffn_norm.weight": ("post_attention_layernorm.weight", Role.NORM),
        "ffn_gate.weight": ("mlp.gate_proj.weight", Role.MLP_GATE),
        "ffn_up.weight": ("mlp.up_proj.weight", Role.MLP_UP),
        "ffn_down.weight": ("mlp.down_proj.weight", Role.MLP_DOWN),
    },
)

#: architecture id (GGUF ``general.architecture`` / HF ``model_type``) -> table
ARCHITECTURES: dict[str, ArchSpec] = {"qwen3": _QWEN3}

# Layer index: canonical decimal, at most 6 digits.
_INDEX = r"(0|[1-9][0-9]{0,5})"


def _unknown(stored_name: str) -> NameMapping:
    return NameMapping(stored_name, Role.OTHER, None, False)


def is_known_architecture(architecture: str | None) -> bool:
    return architecture in ARCHITECTURES


def _split_block(prefix: str, name: str) -> tuple[int, str] | None:
    m = re.fullmatch(re.escape(prefix) + r"\." + _INDEX + r"\.(.+)", name, flags=re.DOTALL)
    if m is None:
        return None
    return int(m.group(1)), m.group(2)


def from_gguf(architecture: str | None, stored_name: str) -> NameMapping:
    """Map a GGUF tensor name to its canonical name, role and layer."""
    spec = ARCHITECTURES.get(architecture) if architecture is not None else None
    if spec is None:
        return _unknown(stored_name)
    hit = spec.top.get(stored_name)
    if hit is not None:
        return NameMapping(hit[0], hit[1], None, True)
    split = _split_block(spec.gguf_block_prefix, stored_name)
    if split is not None:
        layer, suffix = split
        hit = spec.block.get(suffix)
        if hit is not None:
            return NameMapping(f"{spec.hf_block_prefix}.{layer}.{hit[0]}", hit[1], layer, True)
    return _unknown(stored_name)


def from_hf(architecture: str | None, stored_name: str) -> NameMapping:
    """Assign role and layer to an HF tensor name (already canonical)."""
    spec = ARCHITECTURES.get(architecture) if architecture is not None else None
    if spec is None:
        return _unknown(stored_name)
    hit = spec._top_hf.get(stored_name)
    if hit is not None:
        return NameMapping(stored_name, hit[1], None, True)
    split = _split_block(spec.hf_block_prefix, stored_name)
    if split is not None:
        layer, suffix = split
        hit = spec._block_hf.get(suffix)
        if hit is not None:
            return NameMapping(stored_name, hit[1], layer, True)
    return _unknown(stored_name)


def to_gguf(architecture: str | None, canonical_name: str) -> str | None:
    """GGUF name of a canonical name, or None if it is not in the table."""
    spec = ARCHITECTURES.get(architecture) if architecture is not None else None
    if spec is None:
        return None
    hit = spec._top_hf.get(canonical_name)
    if hit is not None:
        return hit[0]
    split = _split_block(spec.hf_block_prefix, canonical_name)
    if split is not None:
        layer, suffix = split
        hit = spec._block_hf.get(suffix)
        if hit is not None:
            return f"{spec.gguf_block_prefix}.{layer}.{hit[0]}"
    return None

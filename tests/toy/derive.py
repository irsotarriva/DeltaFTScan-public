"""Ground-truth derivatives of a weight dict (canonical name -> float32 array).

Every function returns a new dict that shares the untouched arrays with the input and
never modifies an input array. They work on plain dicts of arrays with Hugging Face
Qwen3-style tensor names. The arrays and projection directions are synthetic.

    weights = toy_weights(seed=0)
    ft = abliterate(merged_lora(weights, rank=4), random_direction(64, seed=1))
    write_toy_gguf(path, weights=ft, dtype="Q8_0")
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

import numpy as np

from tests.toy import transforms
from tests.toy.transforms import lora_delta, random_direction  # noqa: F401  (part of this module's interface)

Weights = dict[str, np.ndarray]

#: role name -> tensor name suffix inside a block
ROLE_SUFFIX = {
    "attn_q": "self_attn.q_proj.weight",
    "attn_k": "self_attn.k_proj.weight",
    "attn_v": "self_attn.v_proj.weight",
    "attn_o": "self_attn.o_proj.weight",
    "mlp_gate": "mlp.gate_proj.weight",
    "mlp_up": "mlp.up_proj.weight",
    "mlp_down": "mlp.down_proj.weight",
}
ALL_LINEAR = tuple(ROLE_SUFFIX)
#: roles whose output is the residual stream
RESIDUAL_WRITERS = ("attn_o", "mlp_down")
EMBEDDING = "model.embed_tokens.weight"

_BLOCK = re.compile(r"model\.layers\.(\d+)\.(.+)")


def tensor_name(layer: int, role: str) -> str:
    return f"model.layers.{layer}.{ROLE_SUFFIX[role]}"


def tensors_of(weights: Mapping[str, np.ndarray], roles: Iterable[str], layers: Iterable[int] | None = None) -> list[str]:
    """Names of the tensors with one of ``roles`` (in ``layers``, default all), in the
    order of the dict."""
    suffixes = {ROLE_SUFFIX[r] for r in roles}
    wanted = None if layers is None else set(layers)
    out = []
    for name in weights:
        m = _BLOCK.fullmatch(name)
        if m and m.group(2) in suffixes and (wanted is None or int(m.group(1)) in wanted):
            out.append(name)
    return out


_rng = transforms.tensor_rng


def merged_lora(
    weights: Mapping[str, np.ndarray],
    rank: int,
    roles: Iterable[str] = ("attn_q", "attn_v"),
    scale: float = 0.05,
    seed: int = 0,
    layers: Iterable[int] | None = None,
    flat: bool = True,
) -> Weights:
    """``W + B A`` on every tensor of ``roles``: a merged LoRA of rank ``rank`` whose
    delta has ``scale`` times the Frobenius norm of the tensor it is added to."""
    out = dict(weights)
    for name in tensors_of(weights, roles, layers):
        out[name] = transforms.add_lora(weights[name], name, rank, scale, seed, flat)
    return out


def abliterate(
    weights: Mapping[str, np.ndarray],
    direction: np.ndarray,
    strength: float = 1.0,
    include_embedding: bool = True,
    layers: Iterable[int] | None = None,
) -> Weights:
    """Project ``direction`` out of everything that writes to the residual stream:
    ``W <- (I - strength r r^T) W`` for ``attn_o`` and ``mlp_down``, and
    ``E <- E (I - strength r r^T)`` for the embedding (its rows are residual vectors)."""
    out = dict(weights)
    for name in tensors_of(weights, RESIDUAL_WRITERS, layers):
        out[name] = transforms.project_out(weights[name], direction, strength)
    if include_embedding and EMBEDDING in weights:
        out[EMBEDDING] = transforms.project_out_rows(weights[EMBEDDING], direction, strength)
    return out


def rank1_edit(
    weights: Mapping[str, np.ndarray],
    layer: int,
    role: str = "mlp_down",
    scale: float = 0.05,
    seed: int = 0,
) -> Weights:
    """Add ``s u v^T`` (unit ``u``, ``v``) to one matrix, with ``s = scale * |W|_F``:
    the form of a ROME-style edit."""
    name = tensor_name(layer, role)
    out = dict(weights)
    out[name] = transforms.add_rank1(weights[name], name, scale, seed)
    return out


def dense_noise(
    weights: Mapping[str, np.ndarray],
    scale: float = 0.01,
    seed: int = 0,
    roles: Iterable[str] | None = None,
    layers: Iterable[int] | None = None,
) -> Weights:
    """Add white Gaussian noise of relative Frobenius norm ``scale`` to every matrix
    (2-D tensor), or only to the tensors of ``roles`` / ``layers`` when given: a stand-in
    for a full fine-tune, which has no low-rank structure."""
    if roles is None and layers is None:
        names = [n for n, w in weights.items() if w.ndim >= 2]
    else:
        names = tensors_of(weights, ALL_LINEAR if roles is None else roles, layers)
    out = dict(weights)
    for name in names:
        out[name] = transforms.add_dense_noise(weights[name], name, scale, seed)
    return out


def shift_embedding_rows(
    weights: Mapping[str, np.ndarray],
    rows: Iterable[int],
    scale: float = 0.5,
    seed: int = 0,
    name: str = EMBEDDING,
) -> Weights:
    """Move the given embedding rows (token ids) by a random vector of ``scale`` times
    the row's own norm."""
    out = dict(weights)
    out[name] = transforms.shift_rows(weights[name], name, rows, scale, seed)
    return out

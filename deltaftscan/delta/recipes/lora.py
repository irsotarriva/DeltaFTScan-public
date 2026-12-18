"""Merged LoRA: a small, consistent rank above the noise edge on a subset of roles and
layers, with those tensors at the noise floor once that rank is removed.

Per tensor the rank is the number of residual singular values above the tensor's
detection threshold: the noise edge with its safety factor, or, for an exact
(noise-free) delta, the numerical floor of the Gram route, in which case it is the
numerical rank.

A tensor is "touched" when that rank is between 1 and ``LORA_MAX_RANK_FRACTION`` of
its smaller dimension and the tensor is at the floor without those components. The
modal rank over touched tensors is the reported rank. With consistent ranks the fit
is "yes" and each tensor gives up at most the modal rank (an extra component in one
tensor stays in the residual); with scattered ranks, which is what a LoRA near the
noise edge looks like, the fit is "partial" and each tensor gives up its own rank.

The embedding and the output matrix are not LoRA targets here.
"""

from __future__ import annotations

from collections import Counter

from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel, TensorState, no_fit
from deltaftscan.delta.thresholds import LORA_CONSISTENT_YES, LORA_MAX_RANK_FRACTION, LORA_MIN_TENSORS
from deltaftscan.io.source import Role

NAME = "lora"
_EXCLUDED = (Role.EMBED, Role.UNEMBED)


def _low_rank(state: TensorState) -> int:
    """Rank of a touched tensor, or 0 when the tensor is not low rank plus noise."""
    if not state.is_matrix or state.fp.role in _EXCLUDED or state.at_floor():
        return 0
    k = state.rank_above()
    if k < 1 or k > LORA_MAX_RANK_FRACTION * state.min_dim or k > state.head_values().size:
        return 0
    if state.energy_without_top(k) > state.floor_energy:
        return 0
    return k


def _modal(values: list[int]) -> int:
    """Most frequent value; the smaller one on a tie, so that a tensor with one
    component more than its peers keeps that component in the residual."""
    counts = Counter(values)
    top = max(counts.values())
    return min(k for k, c in counts.items() if c == top)


def detect(model: ResidualModel) -> RecipeFit:
    ranks = {s.name: k for s in model.states.values() if (k := _low_rank(s)) > 0}
    if len(ranks) < LORA_MIN_TENSORS:
        return no_fit(NAME, f"{len(ranks)} low-rank tensors (at least {LORA_MIN_TENSORS} needed)")
    modal = _modal(list(ranks.values()))
    by_role: dict[str, list[int]] = {}
    for name, k in ranks.items():
        by_role.setdefault(model.states[name].fp.role.value, []).append(k)
    role_rank = {role: _modal(ks) for role, ks in sorted(by_role.items())}
    consistent = sum(k == role_rank[model.states[n].fp.role.value] for n, k in ranks.items())
    consistency = consistent / len(ranks)
    full = consistency >= LORA_CONSISTENT_YES

    explained: dict[str, float] = {}
    ops: dict[str, int] = {}
    roles: dict[str, list[int]] = {}
    for name, k in ranks.items():
        state = model.states[name]
        take = min(k, role_rank[state.fp.role.value]) if full else k
        ops[name] = take
        explained[name] = float((state.head_values()[:take] ** 2).sum())
        roles.setdefault(state.fp.role.value, []).append(-1 if state.fp.layer is None else state.fp.layer)

    touched = set(ranks)
    outside = sum(
        max(s.energy - s.noise_energy, 0.0)
        for s in model.states.values()
        if s.name not in touched and not s.at_floor()
    )
    leftover = [n for n, k in ranks.items() if k > ops[n]]
    layers = sorted({layer for ls in roles.values() for layer in ls if layer >= 0})
    parameters = {
        "rank": modal,
        "rank_per_role": role_rank,
        "rank_consistency": consistency,
        "rank_min": min(ranks.values()),
        "rank_max": max(ranks.values()),
        "rank_per_tensor": dict(ranks),
        "touched_tensors": len(ranks),
        "touched_roles": sorted(roles),
        "touched_layers": layers,
        "layers_per_role": {r: sorted(ls) for r, ls in sorted(roles.items())},
        "energy_outside": outside,
    }
    notes = [
        "rank is the number of singular values above the noise edge: components below it are not counted",
        "the weights do not say what the adapter was trained to do",
    ]
    if full:
        residual = "none in the touched tensors"
        if leftover:
            residual = f"{len(leftover)} touched tensors keep components beyond the rank of their role"
    else:
        residual = f"ranks between {min(ranks.values())} and {max(ranks.values())}: no single rank fits"
    return RecipeFit(NAME, "yes" if full else "partial", parameters, explained, residual, notes, ops)


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    for name, k in fit.ops.items():
        model.states[name].subtract_top(k)

"""Localised rank-1 edit (ROME / MEMIT style): one or a few MLP matrices whose
residual is dominated by a single component that the same role in the other layers
does not have.

Test per MLP role, across layers:

* the tensor has at least one singular value above its detection threshold, and the
  top one either carries ``EDIT_RANK1_DOMINANCE`` of the above-threshold energy or
  stands ``EDIT_GAP`` times above the second one (one isolated component on top of a
  dense change);
* robust outlier test: the candidate's top singular value, relative to the norm of
  its base tensor, is at least ``EDIT_OUTLIER_FACTOR`` times the median of the other
  layers of the role (those sit at the noise edge when they are at the floor, and at
  0 when they are untouched);
* at most ``EDIT_MAX_LAYER_FRACTION`` of the layers of that role (at least one) stand
  out like this: a rank-1 change in every layer is a LoRA, not an edit.

A fit always raises an escalation flag in the stack: knowledge-editing and
backdoor-injection methods produce this form, and the weights alone cannot tell them
apart.
"""

from __future__ import annotations

import math

import numpy as np

from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel, TensorState, no_fit
from deltaftscan.delta.thresholds import (
    EDIT_GAP,
    EDIT_MAX_LAYER_FRACTION,
    EDIT_OUTLIER_FACTOR,
    EDIT_RANK1_DOMINANCE,
)
from deltaftscan.io.source import Role

NAME = "edit"
EDIT_ROLES = (Role.MLP_DOWN, Role.MLP_UP, Role.MLP_GATE)


def _relative_top(state: TensorState) -> float:
    """Top residual singular value relative to the norm of the base tensor: the
    measure compared across the layers of one role."""
    top = state.top_value()
    if top <= 0:
        return 0.0
    return top / state.fp.base_norm if state.fp.base_norm > 0 else math.inf


def _is_rank1(state: TensorState) -> bool:
    if state.at_floor() or state.rank_above() < 1:
        return False
    values = state.spectrum()
    above = values[values > state.threshold]
    if float(above[0] ** 2) >= EDIT_RANK1_DOMINANCE * float((above**2).sum()):
        return True
    # one isolated component on top of a dense change
    return values.size > 1 and float(values[0]) >= EDIT_GAP * float(values[1])


def detect(model: ResidualModel) -> RecipeFit:
    edits: list[dict] = []
    for role in EDIT_ROLES:
        states = [s for s in model.matrices() if s.fp.role == role and s.fp.layer is not None]
        if len(states) < 2:
            continue  # no other layer to compare with
        found: list[dict] = []
        for s in states:
            if not _is_rank1(s) or s.head_values().size == 0:
                continue
            others = [_relative_top(o) for o in states if o is not s]
            median = float(np.median(others))
            mine = _relative_top(s)
            if median > 0 and mine < EDIT_OUTLIER_FACTOR * median:
                continue
            top = float(s.head_values()[0])
            found.append(
                {
                    "tensor": s.name,
                    "role": role.value,
                    "layer": s.fp.layer,
                    "singular_value": top,
                    "relative_to_base_norm": top / s.fp.base_norm if s.fp.base_norm > 0 else None,
                    "threshold_ratio": top / s.threshold if s.threshold > 0 else None,
                    "ratio_to_other_layers": mine / median if median > 0 and math.isfinite(mine) else None,
                    "rank_above_edge": s.rank_above(),
                }
            )
        # localised: only a few layers of the role stand out like this
        if found and len(found) <= max(1, int(EDIT_MAX_LAYER_FRACTION * len(states))):
            edits.extend(found)
    if not edits:
        return no_fit(NAME, "no MLP matrix with a rank-1 component that the other layers lack")
    explained = {e["tensor"]: e["singular_value"] ** 2 for e in edits}
    parameters = {"edits": edits, "layers": sorted({e["layer"] for e in edits})}
    notes = [
        "always escalated: a rank-1 change in a single matrix is the form model-editing methods produce; what it changes in the model's behaviour is not tested here",
        "the edited association (key and value) is not decoded at this stage",
    ]
    return RecipeFit(NAME, "yes", parameters, explained, "none in the edited tensors", notes, {n: 1 for n in explained})


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    for name, k in fit.ops.items():
        model.states[name].subtract_top(k)

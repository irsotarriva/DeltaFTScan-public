"""Dense change (full or partial fine-tune): residual above the noise floor with high
effective rank, spread over most layers and roles.

There is no closed form to fit, so this recipe describes instead of reconstructing:
it claims, in every tensor that is above the floor, the energy beyond the predicted
rounding noise. Whether a dense change is acceptable is a question for the card
check ("accepted if declared").

* "yes": at least ``DENSE_MIN_LAYER_SHARE`` of the layers and ``DENSE_MIN_ROLE_SHARE``
  of the linear roles carry above-floor residual, and its energy-weighted effective
  rank (entropy rank / smaller dimension) is at least ``DENSE_MIN_ERANK_RATIO``.
* "partial": the same rank condition, but fewer layers or roles (at least two
  matrices): a dense change confined to part of the model.
* "no" otherwise: low-rank residue that fits no recipe is left unexplained.
"""

from __future__ import annotations

from deltaftscan.delta.recipes.base import LINEAR_ROLES, RecipeFit, ResidualModel, no_fit
from deltaftscan.delta.thresholds import DENSE_MIN_ERANK_RATIO, DENSE_MIN_LAYER_SHARE, DENSE_MIN_ROLE_SHARE

NAME = "dense"


def detect(model: ResidualModel) -> RecipeFit:
    linear = [s for s in model.matrices() if s.fp.role in LINEAR_ROLES]
    above = [s for s in model.states.values() if not s.at_floor()]
    hit = [s for s in above if s.is_matrix and s.fp.role in LINEAR_ROLES]
    if len(hit) < 2:
        return no_fit(NAME, f"{len(hit)} linear matrices above the noise floor")

    layers_all = {s.fp.layer for s in linear}
    roles_all = {s.fp.role for s in linear}
    layer_share = len({s.fp.layer for s in hit}) / len(layers_all)
    role_share = len({s.fp.role for s in hit}) / len(roles_all)
    weight = sum(s.energy for s in hit)
    erank = sum(s.energy * s.effective_rank_ratio() for s in hit) / weight if weight > 0 else 0.0

    explained = {s.name: e for s in above if (e := max(s.energy - s.noise_energy, 0.0)) > 0}
    by_role: dict[str, float] = {}
    by_layer: dict[str, float] = {}
    for s in above:
        e = explained.get(s.name, 0.0)
        by_role[s.fp.role.value] = by_role.get(s.fp.role.value, 0.0) + e
        key = "-" if s.fp.layer is None else str(s.fp.layer)
        by_layer[key] = by_layer.get(key, 0.0) + e
    parameters = {
        "tensors_above_floor": len(above),
        "linear_matrices_above_floor": len(hit),
        "layer_share": layer_share,
        "role_share": role_share,
        "effective_rank_ratio": erank,
        "energy_by_role": by_role,
        "energy_by_layer": by_layer,
    }
    if erank < DENSE_MIN_ERANK_RATIO:
        fit = no_fit(NAME, f"residual is not dense: effective rank ratio {erank:.3f}")
        fit.parameters = parameters
        return fit
    full = layer_share >= DENSE_MIN_LAYER_SHARE and role_share >= DENSE_MIN_ROLE_SHARE
    notes = ["no closed form: the energy profile is all that is reported at weight level"]
    residual = "none" if full else f"dense change confined to {layer_share:.0%} of layers, {role_share:.0%} of roles"
    ops = {s.name: True for s in above}
    return RecipeFit(NAME, "yes" if full else "partial", parameters, explained, residual, notes, ops)


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    for name in fit.ops:
        model.states[name].dense_claimed = True

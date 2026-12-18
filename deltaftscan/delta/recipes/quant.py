"""Quantization (or float re-rounding) only.

Two tests per tensor, both reported:

* **Exact.** Re-encode the finer side with the coarser side's own scheme
  (``deltaftscan.io.quant.quantize``; done during the fingerprint pass) and compare
  the stored blocks bit for bit. Q8_0 and the float casts are deterministic, so a
  true re-encoding reproduces every block. A tensor that passes is fully explained,
  whatever its statistics.
* **Statistical.** The residual norm is within ``RESIDUAL_RATIO_MAX`` of the rounding
  noise predicted from the file, and no singular value stands above the noise edge
  (flat spectrum).

The recipe is called ``quantization`` when a side of some differing tensor is
quantized, ``float_rounding`` when only float dtypes are involved.

In a stack this recipe is the last step: it accounts for what is left at the floor
once the structured recipes are subtracted. In a tensor that is not at the floor it
explains the predicted noise energy and no more.
"""

from __future__ import annotations

import math

from deltaftscan.delta.noise import is_float_dtype
from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel, TensorState

QUANTIZATION = "quantization"
FLOAT_ROUNDING = "float_rounding"


def recipe_name(model: ResidualModel) -> str:
    for s in model.states.values():
        if s.fp.identical == "no" and not (is_float_dtype(s.fp.base_dtype) and is_float_dtype(s.fp.ft_dtype)):
            return QUANTIZATION
    return FLOAT_ROUNDING


def rounding_energy(state: TensorState) -> float:
    """Residual energy of one tensor attributed to rounding."""
    if state.at_floor():
        return state.energy
    return min(state.energy, state.noise_energy)


def detect(model: ResidualModel) -> RecipeFit:
    name = recipe_name(model)
    changed = [s for s in model.states.values() if s.fp.identical == "no"]
    if not changed:
        return RecipeFit(name, "no", residual="all tensors are identical: nothing was rounded")

    schemes: dict[str, int] = {}
    tested = reproduced = blocks = blocks_ok = 0
    not_reproduced: list[str] = []
    at_floor = 0
    above_edge: list[str] = []
    energy = noise = 0.0
    worst = 0.0
    explained: dict[str, float] = {}
    for s in changed:
        key = f"{s.fp.base_dtype}->{s.fp.ft_dtype}"
        schemes[key] = schemes.get(key, 0) + 1
        if s.fp.exact is not None:
            tested += 1
            blocks += s.fp.exact.blocks
            blocks_ok += s.fp.exact.reproduced
            if s.fp.exact.passed:
                reproduced += 1
            else:
                not_reproduced.append(s.name)
        if s.at_floor():
            at_floor += 1
        elif s.rank_above():
            above_edge.append(s.name)
        if not s.exact_reproduced:
            energy += s.energy
            noise += s.noise_energy
            if s.energy > 0:
                worst = max(worst, s.noise_ratio())
        e = rounding_energy(s)
        if e > 0:
            explained[s.name] = e

    ratio = math.sqrt(energy / noise) if noise > 0 else (0.0 if energy <= 0 else math.inf)
    parameters = {
        "schemes": dict(sorted(schemes.items())),
        "exact": {
            "tensors_tested": tested,
            "tensors_reproduced": reproduced,
            "blocks": blocks,
            "blocks_reproduced": blocks_ok,
            "share": blocks_ok / blocks if blocks else None,
        },
        "statistical": {
            "tensors": len(changed),
            "tensors_at_floor": at_floor,
            "tensors_with_values_above_edge": len(above_edge),
            #: residual norm / predicted noise norm over tensors not exactly reproduced
            "noise_ratio": ratio,
            "max_tensor_noise_ratio": worst,
        },
    }
    notes = []
    if tested == 0:
        notes.append("no exact test: both sides use equally fine encodings")
    if at_floor == len(changed):
        fit, residual = "yes", "none above the rounding-noise floor"
    elif explained:
        fit = "partial"
        residual = f"{len(changed) - at_floor} of {len(changed)} tensors are above the rounding-noise floor"
    else:
        fit, residual = "no", "no rounding noise is predicted for the differing tensors"
    if not_reproduced:
        notes.append(
            f"{len(not_reproduced)} of {tested} tested tensors are not reproduced bit for bit by re-encoding"
        )
    return RecipeFit(name, fit, parameters, explained, residual, notes)


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    """Rounding noise is accounted for, not subtracted (its values are unknown)."""

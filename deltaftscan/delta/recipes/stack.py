"""Greedy recipe stacking.

Each round runs the structured detectors on the current residual and takes one:

    abliteration  ->  edit  ->  lora  ->  dense

the first that fits "yes", otherwise the first that fits "partial". Its explained
component is subtracted from every tensor (in the cached singular bases, see
``recipes.base``) and the detectors run again on what is left. The loop ends when
every tensor is at the rounding-noise floor, when nothing fits, or after the dense
recipe (which claims everything above the floor).

Why a fixed order and not "largest explained energy first": on a matrix that carries
both a LoRA and an abliteration, the LoRA fit would also swallow the abliteration's
rank-1 component (it is just one more singular value) and mix the two. Trying the more
specific closed form first keeps the components apart; a recipe that does not really
fit is rejected by its own test, not by the order. The stack is therefore in order of
detection, which need not be the order in which the changes were made.

The rounding recipe (``recipes.quant``) closes the stack: it accounts for the residual
at the floor. What no step explains is the unexplained residual, reported with its
location and its ratio to the noise floor.

Energy bookkeeping (squared Frobenius norms, summed over tensors):

    total = sum(structured steps) + dense + rounding + unexplained
    recipe-explained fraction = 1 - unexplained / total        (1 when total is 0)
    described fraction        = dense / total
    reconstructed fraction    = recipe-explained - described

The dense recipe has no closed form: it describes a change, it does not reconstruct
it. "Explained" in the sense of "reproduced from a recipe with parameters" is the
reconstructed fraction; the described fraction is only labelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from deltaftscan.delta.recipes import abliteration, dense, edit, identical, lora, quant
from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel
from deltaftscan.delta.thresholds import MAX_STACK_STEPS, ROUNDING_STEP_MIN_FRACTION, UNEXPLAINED_MIN_FRACTION
from deltaftscan.io.source import Role

DETECTORS = (abliteration, edit, lora, dense)
MAX_LOCATIONS = 16

#: recipes that label a change without a closed form that reproduces it
DESCRIPTIVE_RECIPES = (dense.NAME,)

FLAG_UNEXPLAINED = "unexplained_residual"
FLAG_EDIT = "localised_edit"
FLAG_ROWS = "embedding_row_outliers"


@dataclass
class StackStep:
    recipe: RecipeFit
    energy: float
    energy_fraction: float

    def to_json(self) -> dict[str, Any]:
        return {**self.recipe.to_json(), "energy": self.energy, "energy_fraction": self.energy_fraction}


@dataclass
class EscalationFlag:
    id: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "reason": self.reason, "evidence": self.evidence}


@dataclass
class RecipeStack:
    steps: list[StackStep]
    total_energy: float
    explained_fraction: float
    unexplained_energy: float
    #: residual norm / predicted noise norm over the tensors with unexplained residual
    unexplained_noise_ratio: float
    #: tensors holding the unexplained residual, largest first
    unexplained_location: list[dict[str, Any]]
    unexplained_by_layer: dict[str, float]
    unexplained_by_role: dict[str, float]
    flags: list[EscalationFlag]
    #: detectors that did not fit in the last round, with their reason
    rejected: list[dict[str, str]]

    @property
    def label(self) -> str:
        return " + ".join(s.recipe.name for s in self.steps) if self.steps else "none"

    @property
    def unexplained_fraction(self) -> float:
        return self.unexplained_energy / self.total_energy if self.total_energy > 0 else 0.0

    @property
    def described_fraction(self) -> float:
        """Share of the delta energy that a step only describes (dense)."""
        return float(sum(s.energy_fraction for s in self.steps if s.recipe.name in DESCRIPTIVE_RECIPES))

    @property
    def reconstructed_fraction(self) -> float:
        """Share of the delta energy reproduced by closed-form recipes (LoRA,
        abliteration, edit, rounding); 1 for an identical pair."""
        return max(self.explained_fraction - self.described_fraction, 0.0)

    def step(self, name: str) -> StackStep | None:
        for s in self.steps:
            if s.recipe.name == name:
                return s
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "steps": [s.to_json() for s in self.steps],
            "total_energy": self.total_energy,
            "recipe_explained_fraction": self.explained_fraction,
            "reconstructed_fraction": self.reconstructed_fraction,
            "described_fraction": self.described_fraction,
            "unexplained": {
                "energy": self.unexplained_energy,
                "energy_fraction": self.unexplained_fraction,
                "noise_ratio": self.unexplained_noise_ratio,
                "location": self.unexplained_location,
                "energy_by_layer": self.unexplained_by_layer,
                "energy_by_role": self.unexplained_by_role,
            },
            "escalation_flags": [f.to_json() for f in self.flags],
            "rejected": self.rejected,
        }


def _fraction(energy: float, total: float) -> float:
    return energy / total if total > 0 else 0.0


def fit_stack(model: ResidualModel) -> RecipeStack:
    """Run the greedy stack on ``model`` (which is consumed: its states end up holding
    the final residual)."""
    total = model.total_energy
    steps: list[StackStep] = []
    rejected: list[dict[str, str]] = []

    same = identical.detect(model)
    if same.fit == "yes":
        steps.append(StackStep(same, 0.0, 0.0))
        return RecipeStack(steps, total, 1.0, 0.0, 0.0, [], {}, {}, _row_flags(model), [])

    for _ in range(MAX_STACK_STEPS):
        if not model.above_floor():
            break
        rejected = []
        chosen = None
        partial = None
        for detector in DETECTORS:
            fit = detector.detect(model)
            if fit.fit == "yes":
                chosen = (detector, fit)
                break
            if fit.fit == "partial" and partial is None:
                partial = (detector, fit)
            elif fit.fit == "no":
                rejected.append({"name": fit.name, "reason": fit.residual})
        chosen = chosen or partial
        if chosen is None:
            break
        detector, fit = chosen
        before = model.residual_energy()
        detector.subtract(model, fit)
        energy = fit.total_explained if detector is dense else before - model.residual_energy()
        steps.append(StackStep(fit, energy, _fraction(energy, total)))
        if detector is dense:
            break

    # Rounding closes the stack; the rest is unexplained.
    rounding = quant.detect(model)
    rounding_energy = 0.0
    unexplained = 0.0
    noise_in_unexplained = 0.0
    residual_in_unexplained = 0.0
    location: list[dict[str, Any]] = []
    by_layer: dict[str, float] = {}
    by_role: dict[str, float] = {}
    for state in model.states.values():
        if state.energy <= 0:
            continue
        r = quant.rounding_energy(state)
        rounding_energy += r
        rest = state.energy - r
        if state.dense_claimed or rest <= 0:
            continue
        unexplained += rest
        noise_in_unexplained += state.noise_energy
        residual_in_unexplained += state.energy
        ratio = state.noise_ratio()
        location.append(
            {
                "tensor": state.name,
                "role": state.fp.role.value,
                "layer": state.fp.layer,
                "energy": rest,
                "energy_fraction": _fraction(rest, total),
                "noise_ratio": ratio if math.isfinite(ratio) else None,
                "rank_above_edge": state.rank_above(),
            }
        )
        key = "-" if state.fp.layer is None else str(state.fp.layer)
        by_layer[key] = by_layer.get(key, 0.0) + rest
        by_role[state.fp.role.value] = by_role.get(state.fp.role.value, 0.0) + rest

    if unexplained <= UNEXPLAINED_MIN_FRACTION * total:
        rounding_energy += unexplained
        unexplained, location, by_layer, by_role = 0.0, [], {}, {}
    location.sort(key=lambda d: (-d["energy"], d["tensor"]))

    fraction = _fraction(rounding_energy, total)
    if rounding.fit != "no" and (fraction >= ROUNDING_STEP_MIN_FRACTION or not steps):
        steps.append(StackStep(rounding, rounding_energy, fraction))

    if noise_in_unexplained > 0:
        noise_ratio = math.sqrt(residual_in_unexplained / noise_in_unexplained)
    else:
        noise_ratio = math.inf if unexplained > 0 else 0.0

    flags: list[EscalationFlag] = []
    if unexplained > 0:
        top = location[0]
        flags.append(
            EscalationFlag(
                FLAG_UNEXPLAINED,
                f"{_fraction(unexplained, total):.3%} of the delta energy is above the rounding-noise floor "
                f"and fits no recipe (largest share in {top['tensor']})",
                {
                    "energy_fraction": _fraction(unexplained, total),
                    "noise_ratio": noise_ratio if math.isfinite(noise_ratio) else None,
                    "tensors": len(location),
                },
            )
        )
    edits = [e for step in steps if step.recipe.name == edit.NAME for e in step.recipe.parameters["edits"]]
    if edits:
        tensors = sorted({e["tensor"] for e in edits})
        flags.append(
            EscalationFlag(
                FLAG_EDIT,
                f"localised rank-1 change in {len(tensors)} MLP matrix(es): " + ", ".join(tensors),
                {"edits": edits},
            )
        )
    flags.extend(_row_flags(model))

    explained = 1.0 - _fraction(unexplained, total) if total > 0 else 1.0
    return RecipeStack(
        steps,
        total,
        explained,
        unexplained,
        noise_ratio if math.isfinite(noise_ratio) else 0.0 if unexplained <= 0 else float("inf"),
        location[:MAX_LOCATIONS],
        dict(sorted(by_layer.items(), key=lambda kv: (-kv[1], kv[0]))),
        dict(sorted(by_role.items(), key=lambda kv: (-kv[1], kv[0]))),
        flags,
        rejected,
    )


def _row_flags(model: ResidualModel) -> list[EscalationFlag]:
    flags = []
    for state in model.states.values():
        fp = state.fp
        if fp.role == Role.EMBED and fp.n_row_outliers:
            rows = [r.row for r in fp.row_outliers]
            flags.append(
                EscalationFlag(
                    FLAG_ROWS,
                    f"{fp.n_row_outliers} embedding row(s) of {fp.name} moved far beyond the other rows",
                    {"tensor": fp.name, "count": fp.n_row_outliers, "rows": rows},
                )
            )
    return flags

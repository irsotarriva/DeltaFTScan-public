"""Identical: every compared tensor has the same bytes or the same values."""

from __future__ import annotations

from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel

NAME = "identical"


def detect(model: ResidualModel) -> RecipeFit:
    fps = [s.fp for s in model.states.values()]
    n_bit = sum(fp.identical == "bit" for fp in fps)
    n_value = sum(fp.identical == "value" for fp in fps)
    different = [fp.name for fp in fps if fp.identical == "no"]
    parameters = {
        "tensors": len(fps),
        "bit_identical": n_bit,
        "value_identical": n_value,
        "different": len(different),
    }
    if not fps:
        return RecipeFit(NAME, "no", parameters, residual="no tensor could be compared")
    if different:
        fit = "partial" if n_bit + n_value else "no"
        return RecipeFit(NAME, fit, parameters, residual=f"{len(different)} of {len(fps)} tensors differ")
    notes = []
    if n_value:
        notes.append(f"{n_value} tensors are stored in another encoding with exactly the same values")
    return RecipeFit(NAME, "yes", parameters, residual="none", notes=notes)


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    """Nothing to subtract: the delta is zero."""

"""Fixtures for the merge-check tests: one toy base and four synthetic fine-tunes."""

from __future__ import annotations

import numpy as np
import pytest
from merge_helpers import base_weights, parent_weights


def _frozen(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    for w in weights.values():
        w.setflags(write=False)
    return weights


@pytest.fixture(scope="session")
def base() -> dict[str, np.ndarray]:
    return _frozen(base_weights())


@pytest.fixture(scope="session")
def parents(base) -> dict[str, dict[str, np.ndarray]]:
    """A dense, B low-rank, C dense, U dense (the undeclared one)."""
    return {name: _frozen(w) for name, w in parent_weights(base).items()}

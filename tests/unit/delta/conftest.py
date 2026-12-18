"""Fixtures of the delta tests: write a toy base and a derivative, run ``analyze_delta``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from deltaftscan.delta import DeltaReport, analyze_delta
from deltaftscan.io import open_source
from tests.toy.models import toy_weights, write_toy_gguf, write_toy_safetensors

#: file kinds understood by ``write_model``
KINDS = ("f32", "bf16", "f16", "q8", "gguf-f32", "gguf-f16", "gguf-bf16")


def write_model(root: Path, name: str, weights: Mapping[str, np.ndarray], kind: str) -> Path:
    """Write ``weights`` as a toy model: safetensors directory (``f32``, ``bf16``,
    ``f16``) or GGUF file (``q8``, ``gguf-f32``, ``gguf-f16``, ``gguf-bf16``)."""
    if kind == "q8":
        return write_toy_gguf(root / f"{name}.gguf", weights=weights, dtype="Q8_0")
    if kind.startswith("gguf-"):
        return write_toy_gguf(root / f"{name}.gguf", weights=weights, dtype=kind[5:].upper())
    return write_toy_safetensors(root / name, weights=weights, dtype=kind.upper())


@pytest.fixture(scope="session")
def base_weights() -> dict[str, np.ndarray]:
    weights = toy_weights(seed=0)
    for w in weights.values():
        w.setflags(write=False)
    return weights


@pytest.fixture
def analyze(tmp_path: Path, base_weights) -> Callable[..., DeltaReport]:
    """``analyze(ft_weights, ft="q8", base="f32", base_weights=None)`` -> DeltaReport."""
    counter = [0]

    def run(ft_weights, ft: str = "f32", base: str = "f32", base_weights_=None, **kwargs) -> DeltaReport:
        counter[0] += 1
        root = tmp_path / f"pair{counter[0]}"
        root.mkdir()
        base_path = write_model(root, "base", base_weights if base_weights_ is None else base_weights_, base)
        ft_path = write_model(root, "ft", ft_weights, ft)
        with open_source(base_path) as b, open_source(ft_path) as f:
            return analyze_delta(b, f, **kwargs)

    return run

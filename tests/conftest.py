"""Shared fixtures: toy models generated at test time (never committed binaries).

Session-scoped paths are read-only by convention; build variants with ``toy_factory``.
Readers memory-map their files: close every source you open (``with`` works), or
Windows cannot remove the temporary directory.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests.toy.models import DEFAULT_CONFIG, ToyConfig, toy_weights, write_toy_gguf, write_toy_safetensors


@pytest.fixture(scope="session")
def toy_config() -> ToyConfig:
    return DEFAULT_CONFIG


@pytest.fixture(scope="session")
def toy_base_weights() -> dict[str, np.ndarray]:
    """Seed-0 toy weights, canonical name -> float32 array. Do not modify in place."""
    weights = toy_weights(seed=0)
    for w in weights.values():
        w.setflags(write=False)
    return weights


@pytest.fixture(scope="session")
def _toy_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("toy")


@pytest.fixture(scope="session")
def toy_gguf_q8(_toy_dir: Path) -> Path:
    return write_toy_gguf(_toy_dir / "toy-q8_0.gguf", seed=0, dtype="Q8_0")


@pytest.fixture(scope="session")
def toy_gguf_f32(_toy_dir: Path) -> Path:
    return write_toy_gguf(_toy_dir / "toy-f32.gguf", seed=0, dtype="F32")


@pytest.fixture(scope="session")
def toy_gguf_f16(_toy_dir: Path) -> Path:
    return write_toy_gguf(_toy_dir / "toy-f16.gguf", seed=0, dtype="F16")


@pytest.fixture(scope="session")
def toy_st_bf16(_toy_dir: Path) -> Path:
    """Toy safetensors model directory, bf16."""
    return write_toy_safetensors(_toy_dir / "toy-st-bf16", seed=0, dtype="BF16")


@pytest.fixture(scope="session")
def toy_st_f32(_toy_dir: Path) -> Path:
    """Toy safetensors model directory, f32."""
    return write_toy_safetensors(_toy_dir / "toy-st-f32", seed=0, dtype="F32")


class ToyFactory:
    """Builds toy variants under a per-test temporary directory."""

    def __init__(self, root: Path):
        self.root = root

    def gguf(self, name: str = "model.gguf", **kwargs) -> Path:
        """``write_toy_gguf`` keyword arguments: seed, dtype, config, overrides,
        weights, metadata."""
        return write_toy_gguf(self.root / name, **kwargs)

    def safetensors(self, name: str = "model-st", **kwargs) -> Path:
        """``write_toy_safetensors`` keyword arguments: seed, dtype, config, overrides,
        weights, shards, sidecars. Returns the directory."""
        return write_toy_safetensors(self.root / name, **kwargs)


@pytest.fixture
def toy_factory(tmp_path: Path) -> ToyFactory:
    return ToyFactory(tmp_path)


@pytest.fixture
def opened() -> Callable:
    """``opened(path)`` opens a source and closes it when the test ends."""
    from deltaftscan.io import open_source

    sources = []

    def _open(path, **kwargs):
        src = open_source(path, **kwargs)
        sources.append(src)
        return src

    yield _open
    for src in sources:
        src.close()

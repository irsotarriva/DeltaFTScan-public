"""Shared contract between file readers and every analysis stage.

Readers (GGUF, safetensors, adapter repos) implement ``TensorSource``. Analysis code
depends only on this module, never on a concrete reader.

Conventions
-----------
* ``TensorInfo.name`` is the canonical name: the Hugging Face name for the architecture
  (``model.layers.3.self_attn.q_proj.weight``). ``stored_name`` is what the file says.
* ``TensorInfo.shape`` is in canonical (HF / PyTorch) order, ``(out_features, in_features)``
  for linear layers. GGUF stores dimensions reversed; readers fix that.
* ``load()`` always returns float32 in canonical shape, dequantized if needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


class Role(str, Enum):
    EMBED = "embed"
    UNEMBED = "unembed"
    ATTN_Q = "attn_q"
    ATTN_K = "attn_k"
    ATTN_V = "attn_v"
    ATTN_O = "attn_o"
    MLP_GATE = "mlp_gate"
    MLP_UP = "mlp_up"
    MLP_DOWN = "mlp_down"
    NORM = "norm"
    BIAS = "bias"
    OTHER = "other"


#: Roles whose output dimension is the residual stream (what abliteration projects).
RESIDUAL_WRITERS = frozenset({Role.EMBED, Role.ATTN_O, Role.MLP_DOWN})


@dataclass(frozen=True)
class TensorInfo:
    name: str
    stored_name: str
    role: Role
    layer: int | None
    shape: tuple[int, ...]
    stored_dtype: str  # "F32", "F16", "BF16", "Q8_0", "Q4_K", ...
    nbytes: int

    @property
    def writes_residual(self) -> bool:
        return self.role in RESIDUAL_WRITERS

    @property
    def is_quantized(self) -> bool:
        return self.stored_dtype not in ("F32", "F16", "BF16", "F64")


class ParseError(Exception):
    """A file violates its format. Carries a short machine-readable ``code``.

    Stage 1 turns these into findings; they must never escape as a crash.
    """

    def __init__(self, code: str, message: str, *, offset: int | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.offset = offset


@runtime_checkable
class TensorSource(Protocol):
    path: Path
    #: "gguf", "safetensors" or "adapter"
    format: str
    #: Architecture id used for name mapping, e.g. "qwen3"; None if unknown.
    architecture: str | None
    #: File-level metadata. GGUF: the KV store. safetensors: ``__metadata__`` plus
    #: sibling config files when present, under keys "config", "generation_config", ...
    metadata: dict[str, Any]
    #: Non-fatal format oddities seen while parsing (trailing bytes, unknown keys...).
    warnings: list[ParseError]

    def tensors(self) -> list[TensorInfo]:
        """All tensors, in file order."""

    def info(self, name: str) -> TensorInfo:
        """Lookup by canonical name. Raises KeyError."""

    def raw_bytes(self, name: str) -> memoryview:
        """Stored bytes of one tensor, zero-copy (memory-mapped)."""

    def sha256(self, name: str) -> str:
        """Hex digest of ``raw_bytes``."""

    def load(self, name: str) -> np.ndarray:
        """float32 array in canonical shape, dequantized if needed."""

    def quant_step(self, name: str) -> np.ndarray | None:
        """Per-element quantization step in canonical shape (float32), or None for
        float tensors. For Q8_0 this is the block scale ``d`` broadcast to its 32
        elements. Rounding-noise variance per element is ``step**2 / 12``."""

    def close(self) -> None: ...

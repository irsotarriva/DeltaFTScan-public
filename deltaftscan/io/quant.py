"""Stored tensor encodings: sizes, dequantization, quantization, quantization step.

One table, ``QUANT_TYPES``, describes every encoding the readers know about. An entry
with ``dequantize=None`` is recognised (its size is validated and it is listed) but
cannot be loaded yet. Adding a K-quant later means filling in the functions of its
entry; nothing else in the readers changes.

All functions work on flat arrays. ``raw`` is the stored bytes (uint8, length
``n_elements // block_size * type_size``); values are float32 of length ``n_elements``.
Block layout follows the stored (C / row-major) order, which for GGUF files equals
row-wise blocking because the row length is a multiple of the block size.

The Q8_0 and BF16 code reproduces llama.cpp / gguf-py bit for bit (checked in tests
against ``gguf.quants``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from deltaftscan.io.source import ParseError

Buffer = bytes | bytearray | memoryview | np.ndarray

_F32 = np.dtype("<f4")
_F16 = np.dtype("<f2")
_F64 = np.dtype("<f8")
_U16 = np.dtype("<u2")
_I16 = np.dtype("<i2")
_U32 = np.dtype("<u4")
_I32 = np.dtype("<i4")


def _as_u8(raw: Buffer) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    return np.frombuffer(raw, dtype=np.uint8)


def _as_f32(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=_F32).reshape(-1)


# --------------------------------------------------------------------------- floats


def _deq_f32(raw: np.ndarray) -> np.ndarray:
    return raw.view(_F32).astype(np.float32, copy=True)


def _q_f32(values: np.ndarray) -> np.ndarray:
    return values.astype(_F32, copy=True).view(np.uint8)


def _deq_f16(raw: np.ndarray) -> np.ndarray:
    return raw.view(_F16).astype(np.float32)


def _q_f16(values: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return values.astype(_F16).view(np.uint8)


def _deq_f64(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return raw.view(_F64).astype(np.float32)


def _q_f64(values: np.ndarray) -> np.ndarray:
    return values.astype(_F64).view(np.uint8)


def _deq_bf16(raw: np.ndarray) -> np.ndarray:
    # Same as gguf-py: the 16 stored bits are the high half of the float32 pattern.
    return (raw.view(_I16).astype(_I32) << 16).view(_F32)


def _q_bf16(values: np.ndarray) -> np.ndarray:
    # Same as ggml_compute_fp32_to_bf16: quiet NaNs, then round to nearest even.
    n = values.view(_U32)
    n = np.where(
        (n & 0x7FFFFFFF) > 0x7F800000,
        (n & np.uint32(0xFFFF0000)) | np.uint32(64 << 16),
        n,
    )
    n = (n.astype(np.uint64) + (0x7FFF + ((n >> 16) & 1))) >> 16
    return n.astype(_U16).view(np.uint8)


# ----------------------------------------------------------------------------- Q8_0

Q8_0_BLOCK = 32
Q8_0_TYPE_SIZE = 2 + Q8_0_BLOCK


def _roundf(n: np.ndarray) -> np.ndarray:
    """C ``roundf``: half away from zero. Same formulation as gguf-py."""
    a = np.abs(n)
    floored = np.floor(a)
    b = floored + np.floor(2 * (a - floored))
    return np.sign(n) * b


def _q_q8_0(values: np.ndarray) -> np.ndarray:
    blocks = values.reshape(-1, Q8_0_BLOCK)
    # float32 throughout, as in ggml-quants.c: d = amax / 127, id = d ? 1 / d : 0.
    with np.errstate(all="ignore"):
        d = np.abs(blocks).max(axis=1, keepdims=True) / 127
        inv = np.where(d == 0, 0, 1 / d)
        qs = _roundf(blocks * inv)
        d16 = d.astype(_F16).view(np.uint8)
        q8 = qs.astype(np.int8).view(np.uint8)
    return np.concatenate([d16, q8], axis=1).reshape(-1)


def _q8_0_split(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blocks = raw.reshape(-1, Q8_0_TYPE_SIZE)
    d = np.ascontiguousarray(blocks[:, :2]).view(_F16).astype(np.float32)
    q = blocks[:, 2:].view(np.int8)
    return d, q


def _deq_q8_0(raw: np.ndarray) -> np.ndarray:
    d, q = _q8_0_split(raw)
    with np.errstate(all="ignore"):
        return (q.astype(np.float32) * d).reshape(-1)


def _step_q8_0(raw: np.ndarray) -> np.ndarray:
    d, _ = _q8_0_split(raw)
    return np.repeat(np.abs(d), Q8_0_BLOCK, axis=1).reshape(-1)


# ---------------------------------------------------------------------------- table


@dataclass(frozen=True)
class QuantType:
    name: str
    #: ggml type id used in GGUF tensor infos; None if the type has no GGUF id.
    ggml_id: int | None
    #: elements per block
    block_size: int
    #: stored bytes per block
    type_size: int
    #: plain float storage (no quantization step)
    is_float: bool = False
    dequantize: Callable[[np.ndarray], np.ndarray] | None = None
    quantize: Callable[[np.ndarray], np.ndarray] | None = None
    #: per-element quantization step from the stored bytes; None for float storage
    step: Callable[[np.ndarray], np.ndarray] | None = None


_QK_K = 256

_TYPES = [
    QuantType("F32", 0, 1, 4, True, _deq_f32, _q_f32),
    QuantType("F16", 1, 1, 2, True, _deq_f16, _q_f16),
    QuantType("BF16", 30, 1, 2, True, _deq_bf16, _q_bf16),
    QuantType("F64", 28, 1, 8, True, _deq_f64, _q_f64),
    QuantType("Q8_0", 8, Q8_0_BLOCK, Q8_0_TYPE_SIZE, False, _deq_q8_0, _q_q8_0, _step_q8_0),
    # Recognised, not loadable yet (phase 8). Sizes as in ggml.
    QuantType("Q4_0", 2, 32, 2 + 16),
    QuantType("Q4_1", 3, 32, 2 + 2 + 16),
    QuantType("Q5_0", 6, 32, 2 + 4 + 16),
    QuantType("Q5_1", 7, 32, 2 + 2 + 4 + 16),
    QuantType("Q8_1", 9, 32, 4 + 4 + 32),
    QuantType("Q2_K", 10, _QK_K, 2 + 2 + _QK_K // 16 + _QK_K // 4),
    QuantType("Q3_K", 11, _QK_K, 2 + _QK_K // 4 + _QK_K // 8 + 12),
    QuantType("Q4_K", 12, _QK_K, 2 + 2 + _QK_K // 2 + 12),
    QuantType("Q5_K", 13, _QK_K, 2 + 2 + _QK_K // 2 + _QK_K // 8 + 12),
    QuantType("Q6_K", 14, _QK_K, 2 + _QK_K // 2 + _QK_K // 4 + _QK_K // 16),
    QuantType("Q8_K", 15, _QK_K, 4 + _QK_K + _QK_K // 8),
    QuantType("IQ2_XXS", 16, _QK_K, 2 + _QK_K // 4),
    QuantType("IQ2_XS", 17, _QK_K, 2 + _QK_K // 4 + _QK_K // 32),
    QuantType("IQ3_XXS", 18, _QK_K, 2 + _QK_K // 4 + _QK_K // 8),
    QuantType("IQ1_S", 19, _QK_K, 2 + _QK_K // 8 + _QK_K // 16),
    QuantType("IQ4_NL", 20, 32, 2 + 16),
    QuantType("IQ3_S", 21, _QK_K, 2 + _QK_K // 4 + _QK_K // 8 + _QK_K // 32 + 4),
    QuantType("IQ2_S", 22, _QK_K, 2 + _QK_K // 4 + _QK_K // 16),
    QuantType("IQ4_XS", 23, _QK_K, 2 + 2 + _QK_K // 2 + _QK_K // 64),
    QuantType("IQ1_M", 29, _QK_K, _QK_K // 8 + _QK_K // 16 + _QK_K // 32),
    QuantType("TQ1_0", 34, _QK_K, 2 + 4 * 13),
    QuantType("TQ2_0", 35, _QK_K, 2 + 64),
    # Integer storage: listed, never loaded as weights.
    QuantType("I8", 24, 1, 1),
    QuantType("I16", 25, 1, 2),
    QuantType("I32", 26, 1, 4),
    QuantType("I64", 27, 1, 8),
    # safetensors-only integer / bool storage (no GGUF id).
    QuantType("U8", None, 1, 1),
    QuantType("U16", None, 1, 2),
    QuantType("U32", None, 1, 4),
    QuantType("U64", None, 1, 8),
    QuantType("BOOL", None, 1, 1),
]

#: name -> description
QUANT_TYPES: dict[str, QuantType] = {t.name: t for t in _TYPES}
#: GGUF tensor type id -> name
GGML_TYPE_NAMES: dict[int, str] = {t.ggml_id: t.name for t in _TYPES if t.ggml_id is not None}


def get_type(dtype: str) -> QuantType:
    try:
        return QUANT_TYPES[dtype]
    except KeyError:
        raise ParseError("unknown_dtype", f"unknown tensor dtype {dtype!r}") from None


def stored_nbytes(dtype: str, n_elements: int) -> int:
    """Stored size of ``n_elements`` values. ``n_elements`` must fill whole blocks."""
    t = get_type(dtype)
    if n_elements < 0 or n_elements % t.block_size != 0:
        raise ParseError(
            "bad_block_count",
            f"{n_elements} elements is not a multiple of the {dtype} block size {t.block_size}",
        )
    return n_elements // t.block_size * t.type_size


def can_load(dtype: str) -> bool:
    t = QUANT_TYPES.get(dtype)
    return t is not None and t.dequantize is not None


def _checked_raw(raw: Buffer, t: QuantType) -> np.ndarray:
    data = _as_u8(raw)
    if data.size % t.type_size != 0:
        raise ParseError(
            "bad_tensor_size",
            f"{data.size} bytes is not a multiple of the {t.name} block size {t.type_size}",
        )
    return data


def dequantize(raw: Buffer, dtype: str) -> np.ndarray:
    """Stored bytes -> flat float32 array. Raises ParseError for types not loadable."""
    t = get_type(dtype)
    if t.dequantize is None:
        raise ParseError("unsupported_dtype", f"loading {dtype} tensors is not supported")
    return t.dequantize(_checked_raw(raw, t))


def quantize(values: np.ndarray, dtype: str) -> np.ndarray:
    """float32 values (any shape, flattened in C order) -> stored bytes (flat uint8)."""
    t = get_type(dtype)
    if t.quantize is None:
        raise ParseError("unsupported_dtype", f"writing {dtype} tensors is not supported")
    flat = _as_f32(values)
    if flat.size % t.block_size != 0:
        raise ParseError(
            "bad_block_count",
            f"{flat.size} elements is not a multiple of the {dtype} block size {t.block_size}",
        )
    return np.ascontiguousarray(t.quantize(flat)).reshape(-1)


def quant_step(raw: Buffer, dtype: str) -> np.ndarray | None:
    """Per-element quantization step (flat float32), or None for float storage."""
    t = get_type(dtype)
    if t.is_float:
        return None
    if t.step is None:
        raise ParseError("unsupported_dtype", f"quantization step of {dtype} is not supported")
    return t.step(_checked_raw(raw, t))


def quantize_q8_0(values: np.ndarray) -> np.ndarray:
    """llama.cpp-exact Q8_0: per block of 32, f16 scale ``d = max|x|/127`` then int8
    ``round(x/d)`` (half away from zero); an all-zero block gets ``d = 0``."""
    return quantize(values, "Q8_0")


def dequantize_q8_0(raw: Buffer) -> np.ndarray:
    return dequantize(raw, "Q8_0")

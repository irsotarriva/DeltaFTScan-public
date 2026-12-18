"""Dequantizers and the Q8_0 quantizer, bit for bit against gguf-py (dev-only oracle)."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGMLQuantizationType, quants as oracle

from deltaftscan.io import quant
from deltaftscan.io.source import ParseError

F32_MAX = float(np.finfo(np.float32).max)


def _bits(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.view(np.uint8).reshape(-1)


def _cases() -> dict[str, np.ndarray]:
    """Float32 inputs of shape (rows, 64): finite values of every magnitude."""
    rng = np.random.default_rng(1234)
    shape = (48, 64)
    normal = rng.standard_normal(shape).astype(np.float32)
    zeros_mixed = normal.copy()
    zeros_mixed[::3] = 0.0  # whole zero blocks
    zeros_mixed[1, :32] = 0.0  # one zero block next to a non-zero one
    zeros_mixed[2, 5] = -0.0
    denormal = (rng.standard_normal(shape) * 1e-41).astype(np.float32)
    tiny = (rng.standard_normal(shape) * 1e-7).astype(np.float32)
    large = (rng.standard_normal(shape) * 1e4).astype(np.float32)
    huge = (rng.standard_normal(shape) * 1e30).astype(np.float32)
    extremes = normal.copy()
    extremes[0, 0] = F32_MAX
    extremes[1, 40] = -F32_MAX
    extremes[2, 1] = np.float32(65504.0)  # largest finite f16
    extremes[3, 2] = np.float32(65520.0)  # rounds to inf in f16
    extremes[4, 3] = np.finfo(np.float32).tiny
    ties = (rng.integers(-254, 255, size=shape) / 2).astype(np.float32)  # x.5 rounding ties
    ties[:, 0] = 127.0
    one_hot = np.zeros(shape, dtype=np.float32)
    one_hot[np.arange(48), rng.integers(0, 64, size=48)] = rng.standard_normal(48).astype(np.float32)
    mixed_scale = (normal * np.float32(10.0) ** rng.integers(-20, 20, size=(48, 1))).astype(np.float32)
    return {
        "normal": normal,
        "zero_blocks": zeros_mixed,
        "all_zero": np.zeros(shape, dtype=np.float32),
        "denormal": denormal,
        "tiny": tiny,
        "large": large,
        "huge": huge,
        "extremes": extremes,
        "ties": ties,
        "one_hot": one_hot,
        "mixed_scale": mixed_scale,
    }


CASES = _cases()
ORACLE_TYPE = {
    "F32": GGMLQuantizationType.F32,
    "F16": GGMLQuantizationType.F16,
    "BF16": GGMLQuantizationType.BF16,
    "Q8_0": GGMLQuantizationType.Q8_0,
}


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "Q8_0"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_quantize_and_dequantize_match_gguf_py(dtype: str, case: str):
    x = CASES[case]
    with np.errstate(all="ignore"):
        expected_raw = oracle.quantize(x, ORACLE_TYPE[dtype])
        expected_values = oracle.dequantize(expected_raw, ORACLE_TYPE[dtype])
    raw = quant.quantize(x, dtype)
    assert raw.dtype == np.uint8 and raw.ndim == 1
    assert np.array_equal(raw, _bits(expected_raw)), "stored bytes differ from gguf-py"

    values = quant.dequantize(raw, dtype)
    assert values.dtype == np.float32 and values.shape == (x.size,)
    # Compare bit patterns, so NaN and signed zero count too.
    assert np.array_equal(_bits(values), _bits(expected_values.astype(np.float32, copy=False)))


@pytest.mark.parametrize("dtype", ["F16", "BF16", "Q8_0"])
def test_dequantize_arbitrary_bytes_matches_gguf_py(dtype: str):
    """Every byte pattern is a valid stored tensor (inf and NaN scales included)."""
    rng = np.random.default_rng(99)
    t = quant.QUANT_TYPES[dtype]
    raw = rng.integers(0, 256, size=(64, 16 * t.type_size), dtype=np.uint8)
    with np.errstate(all="ignore"):
        expected = oracle.dequantize(raw, ORACLE_TYPE[dtype])
    got = quant.dequantize(raw.reshape(-1), dtype)
    assert np.array_equal(_bits(got), _bits(expected.astype(np.float32, copy=False)))


def test_bf16_nan_and_inf_match_gguf_py():
    x = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, F32_MAX], dtype=np.float32)
    x = np.concatenate([x, np.array([0x7F800001, 0xFFC12345], dtype=np.uint32).view(np.float32)])
    expected = oracle.quantize(x, GGMLQuantizationType.BF16)
    assert np.array_equal(quant.quantize(x, "BF16"), _bits(expected))


def test_q8_0_known_values():
    zero = quant.quantize(np.zeros(32, dtype=np.float32), "Q8_0")
    assert zero.tobytes() == bytes(34)  # zero block: scale 0 and all codes 0

    x = np.zeros(32, dtype=np.float32)
    x[0], x[1], x[2], x[3] = 127.0, -127.0, 0.5, -0.5  # d = 1; ties round away from zero
    raw = quant.quantize(x, "Q8_0")
    assert np.frombuffer(raw[:2].tobytes(), dtype="<f2")[0] == 1.0
    assert raw[2:6].view(np.int8).tolist() == [127, -127, 1, -1]
    assert quant.dequantize(raw, "Q8_0")[:4].tolist() == [127.0, -127.0, 1.0, -1.0]


def test_q8_0_step_and_error_bound():
    x = CASES["normal"]
    raw = quant.quantize(x, "Q8_0")
    step = quant.quant_step(raw, "Q8_0")
    values = quant.dequantize(raw, "Q8_0")
    assert step.dtype == np.float32 and step.shape == (x.size,)
    blocks = step.reshape(-1, 32)
    assert np.all(blocks == blocks[:, :1]), "step is constant inside a block"
    d = raw.reshape(-1, 34)[:, :2].copy().view("<f2").astype(np.float32)
    assert np.array_equal(blocks[:, :1], d)
    # Values are integer multiples of the step. Error per element: half a step, plus
    # the f16 rounding of the scale (relative 2**-11) times the largest code (127).
    codes = values / step
    assert np.array_equal(codes, np.round(codes))
    assert np.all(np.abs(values - x.reshape(-1)) <= (0.5 + 127 * 2.0**-11 + 1e-6) * step)
    # Rounding noise is close to uniform: variance step**2 / 12 (contract of quant_step).
    err = (values - x.reshape(-1)) / step
    assert abs(float(np.mean(err**2)) * 12 - 1) < 0.15


def test_quant_step_is_none_for_float_storage():
    raw = quant.quantize(CASES["normal"], "F16")
    assert quant.quant_step(raw, "F16") is None
    assert quant.quant_step(b"\x00" * 8, "F32") is None


def test_stored_nbytes_and_block_checks():
    assert quant.stored_nbytes("F32", 10) == 40
    assert quant.stored_nbytes("Q8_0", 64) == 68
    assert quant.stored_nbytes("Q4_K", 512) == 288
    with pytest.raises(ParseError) as e:
        quant.stored_nbytes("Q8_0", 33)
    assert e.value.code == "bad_block_count"
    with pytest.raises(ParseError):
        quant.quantize(np.zeros(33, dtype=np.float32), "Q8_0")
    with pytest.raises(ParseError) as e:
        quant.dequantize(b"\x00" * 35, "Q8_0")
    assert e.value.code == "bad_tensor_size"


def test_unknown_and_unsupported_types_raise_parse_error():
    with pytest.raises(ParseError) as e:
        quant.dequantize(b"", "Q9_9")
    assert e.value.code == "unknown_dtype"
    for dtype in ("Q4_K", "I64"):
        assert not quant.can_load(dtype)
        with pytest.raises(ParseError) as e:
            quant.dequantize(b"", dtype)
        assert e.value.code == "unsupported_dtype"
    assert quant.can_load("Q8_0") and quant.can_load("BF16")


def test_type_table_matches_gguf_py_sizes():
    from gguf.constants import GGML_QUANT_SIZES

    for t in quant.QUANT_TYPES.values():
        if t.ggml_id is None:
            continue
        oracle_type = GGMLQuantizationType(t.ggml_id)
        assert oracle_type.name == t.name
        assert GGML_QUANT_SIZES[oracle_type] == (t.block_size, t.type_size)
    assert quant.GGML_TYPE_NAMES[8] == "Q8_0"

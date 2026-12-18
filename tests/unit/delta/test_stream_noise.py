"""Streaming of matched tensors and the rounding-noise model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deltaftscan.delta.noise import (
    NoiseAccumulator,
    encoding_floor,
    float_step,
    measure_floor,
    pair_variance,
)
from deltaftscan.delta.stream import open_stream, reencoded_share, rows_per_chunk
from deltaftscan.io import open_source, quant
from tests.toy.safetensors_writer import write_safetensors
from deltaftscan.io.source import Role, TensorInfo
from tests.toy import derive
from tests.toy.models import ToyConfig, toy_weights, write_toy_safetensors
from tests.unit.delta.conftest import write_model

EMBED = "model.embed_tokens.weight"
Q0 = "model.layers.0.self_attn.q_proj.weight"

# ------------------------------------------------------------------------ stream


def test_all_toy_tensors_match(toy_st_f32, toy_gguf_q8, opened):
    stream = open_stream(opened(toy_st_f32), opened(toy_gguf_q8))
    assert len(stream.names) == 24 and stream.skipped == []
    pair = stream.pair(Q0)
    assert (pair.rows, pair.cols) == (64, 64) and not pair.chunked
    (chunk,) = list(pair.chunks())
    assert chunk.base.dtype == np.float32 and chunk.base.shape == (64, 64)
    assert chunk.base_step is None and chunk.ft_step.shape == (64, 64)
    assert chunk.delta().shape == (64, 64)
    one_d = stream.pair("model.norm.weight")
    assert (one_d.rows, one_d.cols) == (1, 64)


def test_chunks_equal_whole(toy_st_bf16, toy_gguf_q8, opened):
    base, ft = opened(toy_st_bf16), opened(toy_gguf_q8)
    whole = next(open_stream(base, ft).pair(EMBED).chunks())
    pair = open_stream(base, ft, max_elements=64 * 100).pair(EMBED)
    assert pair.chunked and pair.rows_per_chunk == 100
    chunks = list(pair.chunks())
    assert [(c.start, c.stop) for c in chunks] == [(0, 100), (100, 200), (200, 300), (300, 400), (400, 500), (500, 512)]
    assert np.array_equal(np.concatenate([c.base for c in chunks]), whole.base)
    assert np.array_equal(np.concatenate([c.ft for c in chunks]), whole.ft)
    assert np.array_equal(np.concatenate([c.ft_step for c in chunks]), whole.ft_step)
    assert b"".join(bytes(c.ft_raw) for c in chunks) == bytes(whole.ft_raw)


def test_skipped_tensors_have_reasons(tmp_path, opened):
    untied = ToyConfig(tie_embeddings=False)
    base_w = toy_weights(0, untied)
    ft_w = dict(toy_weights(0))
    ft_w[Q0] = np.zeros((32, 64), dtype=np.float32)  # reshaped
    ft_w["extra.weight"] = np.ones((4, 4), dtype=np.float32)
    base_w["counts"] = np.arange(8, dtype=np.int64)  # not loadable as weights
    ft_w["counts"] = np.arange(8, dtype=np.int64)
    base = write_toy_safetensors(tmp_path / "b", weights=None, config=untied, dtype="F32")
    write_safetensors(base / "model.safetensors", base_w, dtype="F32")
    ft = write_toy_safetensors(tmp_path / "f", dtype="F32")
    write_safetensors(ft / "model.safetensors", ft_w, dtype="F32")
    stream = open_stream(opened(base), opened(ft))
    reasons = {s.name: s.reason for s in stream.skipped}
    assert reasons == {
        Q0: "shape_mismatch",
        "lm_head.weight": "only_in_base",
        "extra.weight": "only_in_ft",
        "counts": "unsupported_dtype",
    }
    assert len(stream.names) == 23 and Q0 not in stream.names


def test_reencoded_share(base_weights):
    w = base_weights[Q0]
    raw = memoryview(quant.quantize(w, "Q8_0"))
    assert reencoded_share(w, raw, "Q8_0") == (128, 128)
    moved = w.copy()
    moved[0, 0] += 1.0  # one block of 32 changes its scale and its codes
    hits, blocks = reencoded_share(moved, raw, "Q8_0")
    assert (hits, blocks) == (127, 128)
    assert reencoded_share(w, None, "Q8_0") is None
    assert reencoded_share(w, raw, "Q4_K") is None  # no writer for this scheme


# ------------------------------------------------------------------------- noise


def test_float_step_is_the_ulp():
    x = np.array([1.0, 1.5, 2.0, 0.75, -3.0, 0.0, 1e-6], dtype=np.float32)
    assert float_step(x, "BF16").tolist()[:6] == [2**-7, 2**-7, 2**-6, 2**-8, 2**-6, 0.0]
    assert float_step(x, "F16").tolist()[:6] == [2**-10, 2**-10, 2**-9, 2**-11, 2**-9, 0.0]
    assert float_step(x, "F16")[6] == 2**-24  # below 2**-14: subnormal spacing
    assert float_step(x, "BF16")[6] == 2.0 ** (math.floor(math.log2(1e-6)) - 7)
    # the ulp really is the grid spacing: the next representable value is one step away
    for dtype in ("BF16", "F16"):
        v = np.array([0.0123, 0.5, 3.3], dtype=np.float32)
        stored = quant.dequantize(quant.quantize(v, dtype), dtype)
        up = quant.dequantize(quant.quantize(stored + 0.75 * float_step(stored, dtype), dtype), dtype)
        assert np.allclose(up - stored, float_step(stored, dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["Q8_0", "BF16", "F16"])
def test_predicted_noise_matches_measured_on_toy_weights(dtype, base_weights):
    for name, w in base_weights.items():
        if w.ndim < 2:
            continue
        m = encoding_floor(w, dtype, name)
        # 2,048 to 32,768 elements: a few percent of scatter
        assert 0.95 < m.ratio < 1.05, (name, m.ratio)


@pytest.mark.parametrize("dtype,low,high", [("Q8_0", 0.975, 1.0), ("BF16", 0.98, 1.02), ("F16", 0.98, 1.02)])
def test_predicted_noise_matches_measured_on_2048(dtype, low, high):
    w = (0.02 * np.random.default_rng(7).standard_normal((2048, 2048))).astype(np.float32)
    m = encoding_floor(w, dtype)
    # Q8_0 sits slightly below 1: the largest value of each block of 32 is stored
    # exactly, so 31 of 32 values carry the uniform error.
    assert low < m.ratio < high, m.ratio
    if dtype != "Q8_0":
        assert m.measured <= math.sqrt(3) * m.predicted  # hard bound |error| <= ulp / 2


def test_heavy_tailed_weights_keep_the_prediction():
    rng = np.random.default_rng(3)
    w = (0.02 * rng.standard_t(3, size=(512, 1024))).astype(np.float32)
    for dtype in ("Q8_0", "BF16", "F16"):
        assert 0.95 < encoding_floor(w, dtype).ratio < 1.05


def test_measure_floor_between_two_encodings(toy_st_f32, toy_gguf_q8, toy_gguf_f16, toy_st_bf16, opened):
    for other in (toy_gguf_q8, toy_gguf_f16, toy_st_bf16):
        floors = measure_floor(opened(toy_st_f32), opened(other))
        assert len(floors) == 24
        matrices = [f for f in floors if f.predicted > 0 and "norm" not in f.name]
        assert len(matrices) == 15
        for f in matrices:
            assert 0.94 < f.ratio < 1.06, (f.name, f.ratio)
        total = math.sqrt(sum(f.measured**2 for f in matrices) / sum(f.predicted**2 for f in matrices))
        assert 0.97 < total < 1.03


def test_both_sides_add(tmp_path, base_weights, opened):
    # Q8_0 base, bf16 derivative, one float32 source: two independent rounding errors.
    a = write_model(tmp_path, "a", base_weights, "q8")
    b = write_model(tmp_path, "b", base_weights, "bf16")
    floors = [f for f in measure_floor(opened(a), opened(b)) if "norm" not in f.name]
    total = math.sqrt(sum(f.measured**2 for f in floors) / sum(f.predicted**2 for f in floors))
    assert 0.97 < total < 1.03
    q8 = sum(encoding_floor(base_weights[f.name], "Q8_0").predicted ** 2 for f in floors)
    bf16 = sum(encoding_floor(base_weights[f.name], "BF16").predicted ** 2 for f in floors)
    both = sum(f.predicted**2 for f in floors)
    assert both == pytest.approx(q8 + bf16, rel=0.01)
    assert bf16 > 0.05 * q8  # the second term is not negligible


def test_two_q8_files_of_nearly_equal_sources_stay_below_the_prediction(tmp_path, base_weights, opened):
    # The model assumes independent rounding errors. Two Q8_0 files of sources closer
    # than one quantization step round the same way: the delta is far below the sum
    # of both floors. The prediction errs on the quiet side (no false flag).
    other = derive.dense_noise(base_weights, scale=1e-4, seed=5)
    a = write_model(tmp_path, "a", base_weights, "q8")
    b = write_model(tmp_path, "b", other, "q8")
    floors = [f for f in measure_floor(opened(a), opened(b)) if "norm" not in f.name]
    total = math.sqrt(sum(f.measured**2 for f in floors) / sum(f.predicted**2 for f in floors))
    assert total < 0.5


def test_float_base_rounding_counts_only_when_both_are_roundings(tmp_path, base_weights, opened):
    # (1) bf16 base and f32 derivative with the same source: the bf16 rounding of the
    # base is the whole delta, and it is predicted.
    bf16 = write_model(tmp_path, "bf16", base_weights, "bf16")
    f32 = write_model(tmp_path, "f32", base_weights, "f32")
    same_source = {f.name: f for f in measure_floor(opened(bf16), opened(f32))}
    assert 0.95 < same_source[Q0].ratio < 1.05
    # (2) f32 derivative computed from the stored bf16 values: the base's rounding is
    # not in the delta, so the floor is the float32 one and the LoRA stands far above it.
    with open_source(bf16) as src:
        stored = {t.name: src.load(t.name) for t in src.tensors()}
    lora = write_model(tmp_path, "lora", derive.merged_lora(stored, rank=2, scale=0.01), "f32")
    derived = {f.name: f for f in measure_floor(opened(bf16), opened(lora))}
    assert derived[Q0].ratio > 1e3
    assert derived[Q0].predicted < 1e-3 * same_source[Q0].predicted
    # untouched tensors are value-identical: nothing measured
    assert derived[EMBED].measured == 0.0


def test_noise_accumulator_edge_and_sigma():
    var = np.full((10, 40), 4.0)
    acc = NoiseAccumulator(10, 40)
    acc.add(var[:6])
    acc.add(var[6:])
    est = acc.result()
    assert est.energy == 1600.0 and est.sigma == 2.0 and est.frobenius == 40.0
    assert est.edge == pytest.approx(2.0 * (math.sqrt(10) + math.sqrt(40)))
    assert est.nominal_edge == pytest.approx(est.edge)
    # unequal variances: the edge follows the loudest row and column
    var[3] = 100.0
    acc = NoiseAccumulator(10, 40)
    acc.add(var)
    assert acc.result().edge > acc.result().nominal_edge


def test_pair_variance_rules():
    x = np.full((1, 32), 0.5, dtype=np.float32)
    step = np.full((1, 32), 0.01, dtype=np.float32)
    q = 0.01**2 / 12
    bf = (2.0**-8) ** 2 / 12
    assert pair_variance(x, x, "F32", "Q8_0", None, step)[0, 0] == pytest.approx(q)
    assert pair_variance(x, x, "Q8_0", "Q8_0", step, step)[0, 0] == pytest.approx(2 * q)
    assert pair_variance(x, x, "F32", "BF16", None, None)[0, 0] == pytest.approx(bf)
    # a bf16 base under a quantized derivative never counts
    assert pair_variance(x, x, "BF16", "Q8_0", None, step, include_base_float=True)[0, 0] == pytest.approx(q)
    # a bf16 base under an f32 derivative counts only on request
    f32 = (4 * 2.0**-24) ** 2 / 12
    assert pair_variance(x, x, "BF16", "F32", None, None)[0, 0] == pytest.approx(f32)
    assert pair_variance(x, x, "BF16", "F32", None, None, include_base_float=True)[0, 0] == pytest.approx(bf + f32)


def test_rows_that_are_not_whole_blocks_are_never_sliced():
    # (the GGUF reader rejects such tensors today; the stream must still not slice them)
    odd = TensorInfo("odd", "odd", Role.OTHER, None, (64, 48), "Q8_0", 64 * 48 // 32 * 34)
    even = TensorInfo("even", "even", Role.OTHER, None, (64, 64), "Q8_0", 64 * 64 // 32 * 34)
    assert rows_per_chunk(odd, max_elements=100) == 64
    assert rows_per_chunk(even, max_elements=640) == 10
    assert rows_per_chunk(even, max_elements=64 * 64) == 64

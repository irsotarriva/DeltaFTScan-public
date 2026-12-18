"""Unit tests of the building blocks: Gram fits, noise model, streaming, statistics."""

from __future__ import annotations

import numpy as np
import pytest

from deltaftscan.delta import merge_constants as C
from deltaftscan.delta.merge import _rounded
from deltaftscan.delta.merge_elementwise import slope_step, spectrum_summary
from deltaftscan.delta.merge_fit import delta_basis, gram, solve, weight_basis, weights_from_fit
from deltaftscan.delta.merge_stream import load_piece, make_plan, pieces_of, sketch_positions, ulp
from deltaftscan.io import open_source, quant
from tests.toy.models import write_toy_gguf


def _sources(k: int, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n)
    parents = [base + 0.1 * rng.standard_normal(n) for _ in range(k)]
    return base, parents


def _delta_gram(base, parents, merged):
    return gram([*[p - base for p in parents], base, merged - base])


def test_delta_fit_recovers_coefficients_exactly():
    base, parents = _sources(3, 5000)
    merged = base + 0.5 * (parents[0] - base) + 0.3 * (parents[1] - base) - 0.2 * (parents[2] - base)
    fit = solve(_delta_gram(base, parents, merged), delta_basis(3), np.zeros(5), 5000, range(3), 4)
    np.testing.assert_allclose(fit.coef, [0.5, 0.3, -0.2], atol=1e-10)
    assert fit.is_at_noise and fit.r2 > 1 - 1e-12 and all(fit.identifiable) and fit.cond < 2


def test_weight_basis_gives_full_model_weights():
    _, parents = _sources(3, 5000, seed=1)
    merged = 0.7 * parents[0] + 0.25 * parents[1] + 0.15 * parents[2]  # sums to 1.1
    g = gram([parents[0], parents[1] - parents[0], parents[2] - parents[0], merged - parents[0]])
    fit = solve(g, weight_basis(3), np.zeros(5), 5000, range(3), 3)
    w, cov, ident = weights_from_fit(fit)
    np.testing.assert_allclose(w, [0.7, 0.25, 0.15], atol=1e-9)
    assert all(ident) and cov.shape == (3, 3)


def test_noise_correction_removes_attenuation():
    """Noisy copies of the parents bias plain least squares towards zero; subtracting
    the known noise energy from the Gram matrix removes the bias."""
    n = 200_000
    rng = np.random.default_rng(12)  # not the seed of the sources: the noise must be independent
    base, parents = _sources(2, n, seed=2)
    merged = base + 0.6 * (parents[0] - base) + 0.4 * (parents[1] - base)
    sd = 0.05  # half the delta's standard deviation
    noisy = [x + sd * rng.standard_normal(n) for x in (base, *parents, merged)]
    q = np.full(4, sd * sd * n)
    g = _delta_gram(noisy[0], noisy[1:3], noisy[3])
    plain = solve(g, delta_basis(2), np.zeros(4), n, range(2), 3)
    fixed = solve(g, delta_basis(2), q, n, range(2), 3)
    assert abs(plain.coef[0] - 0.6) > 0.05
    np.testing.assert_allclose(fixed.coef, [0.6, 0.4], atol=0.01)
    assert fixed.is_at_noise and 0.9 < fixed.rss / fixed.noise < 1.1
    assert not plain.is_at_noise


def test_collinear_regressors_are_not_identifiable():
    base, parents = _sources(2, 5000, seed=3)
    twin = parents[0] + 1e-6 * (parents[1] - base)
    merged = base + 0.3 * (parents[0] - base) + 0.3 * (twin - base) + 0.4 * (parents[1] - base)
    fit = solve(_delta_gram(base, [parents[0], twin, parents[1]], merged), delta_basis(3), np.zeros(5), 5000, range(3), 4)
    assert list(fit.identifiable) == [False, False, True]
    assert fit.cond > C.COND_MAX
    assert abs(fit.coef[0] + fit.coef[1] - 0.6) < 1e-4 and abs(fit.coef[2] - 0.4) < 1e-4
    assert fit.is_at_noise  # the combination is still fitted


def test_regressor_without_signal_is_inactive():
    base, parents = _sources(1, 5000, seed=4)
    merged = base + 0.5 * (parents[0] - base)
    fit = solve(_delta_gram(base, [parents[0], base.copy()], merged), delta_basis(2), np.zeros(4), 5000, range(2), 3)
    assert list(fit.active) == [True, False]
    assert abs(fit.coef[0] - 0.5) < 1e-10 and fit.coef[1] == 0.0


@pytest.mark.parametrize(("dtype", "np_dtype"), [("F32", np.float32), ("F16", np.float16)])
def test_ulp_matches_numpy_spacing(dtype, np_dtype):
    x = np.array([1e-3, 0.02, 0.75, 1.0, 3.5], dtype=np_dtype)
    np.testing.assert_allclose(ulp(x.astype(np.float64), dtype), np.spacing(x).astype(np.float64))


def test_ulp_bf16_is_the_rounding_step():
    x = np.linspace(0.01, 2.0, 1000).astype(np.float32)
    rounded = quant.dequantize(quant.quantize(x, "BF16"), "BF16")
    err = np.abs(rounded.astype(np.float64) - x)
    assert np.all(err <= 0.5 * ulp(x.astype(np.float64), "BF16") * (1 + 1e-6))
    assert err.max() > 0.2 * ulp(np.array([1.5]), "BF16")[0]


@pytest.mark.parametrize("dtype", ["F32", "F16", "Q8_0"])
def test_row_chunks_equal_the_whole_tensor(tmp_path, dtype):
    path = write_toy_gguf(tmp_path / "m.gguf", seed=3, dtype=dtype)
    with open_source(path) as src:
        info = src.info("model.embed_tokens.weight")
        whole = load_piece(src, pieces_of(info)[0], is_input=False)
        chunks = pieces_of(info, chunk_elements=5000)
        assert len(chunks) > 3 and chunks[0].rows == (0, 5000 // 64)
        parts = [load_piece(src, p, is_input=False) for p in chunks]
        np.testing.assert_array_equal(np.concatenate([p.values for p in parts]), whole.values)
        np.testing.assert_array_equal(np.concatenate([p.noise_var for p in parts]), whole.noise_var)
        assert whole.quantized == (dtype == "Q8_0")
        assert (whole.noise_var > 0).all() and whole.noise_energy > 0
        assert load_piece(src, chunks[0], is_input=True).noise_energy == (parts[0].noise_energy if dtype == "Q8_0" else 0.0)


def test_q8_noise_model_matches_measured_rounding_error(tmp_path):
    """The predicted noise energy (sum of step^2 / 12) is the measured one to a few percent."""
    f32 = write_toy_gguf(tmp_path / "a.gguf", seed=5, dtype="F32")
    q8 = write_toy_gguf(tmp_path / "b.gguf", seed=5, dtype="Q8_0")
    with open_source(f32) as a, open_source(q8) as b:
        info = b.info("model.embed_tokens.weight")
        piece = pieces_of(info)[0]
        exact = load_piece(a, piece, is_input=True).values
        noisy = load_piece(b, piece, is_input=True)
        measured = float(np.sum((noisy.values - exact) ** 2))
        assert 0.9 < measured / noisy.noise_energy < 1.1


def test_plan_skips_tensors_that_cannot_be_compared(tmp_path):
    a = write_toy_gguf(tmp_path / "a.gguf", seed=0, dtype="F32")
    extra = {"model.layers.1.mlp.up_proj.weight": None, "model.norm.weight": np.ones(32, dtype=np.float32)}
    b = write_toy_gguf(tmp_path / "b.gguf", seed=0, dtype="F32", overrides=extra)
    with open_source(a) as merged, open_source(b) as other:
        plan = make_plan(merged, [("P", other)])
    reasons = {s["name"]: s["reason"] for s in plan.skipped}
    assert reasons["model.layers.1.mlp.up_proj.weight"] == "not present in P"
    assert "shape" in reasons["model.norm.weight"]
    assert len(plan.fitted) == 24 - 2


def test_sketch_positions_depend_on_size_only():
    assert list(sketch_positions(5)) == [0, 1, 2, 3, 4]
    pos = sketch_positions(1_000_000)
    assert len(pos) == C.SKETCH_SIZE and pos[0] == 0 and pos[-1] == 999_999


def test_slope_step_finds_a_trim_threshold():
    den = np.linspace(1.0, 50.0, C.SLOPE_BINS)
    slope = np.where(np.arange(C.SLOPE_BINS) < 30, 0.01, 0.7)
    step = slope_step(slope * den, den)
    assert step["kept_fraction"] == pytest.approx(0.4) and step["low"] < 0.02 and step["high"] == pytest.approx(0.7)
    flat = slope_step(0.5 * den, den)
    assert flat["low"] == pytest.approx(0.5) and flat["high"] == pytest.approx(0.5)
    assert slope_step(np.zeros(C.SLOPE_BINS), np.zeros(C.SLOPE_BINS)) is None


def test_spectrum_summary_separates_low_rank_from_dense():
    rng = np.random.default_rng(6)
    low = np.outer(rng.standard_normal(48), rng.standard_normal(64))
    dense = rng.standard_normal((48, 64))
    s_low, s_dense = spectrum_summary(low, 0.0), spectrum_summary(dense, float(dense.size))
    assert s_low["stable_rank"] == pytest.approx(1.0) and s_low["top_energy_fraction"] == pytest.approx(1.0)
    assert s_dense["stable_rank"] > 10
    exact = np.linalg.svd(dense, compute_uv=False)
    assert s_dense["sigma_top"][0] == pytest.approx(exact[0], rel=1e-3)
    # pure unit-variance noise: largest singular value near sqrt(rows) + sqrt(cols)
    assert 0.8 < s_dense["sigma_top"][0] / s_dense["noise_sigma_edge"] < 1.1
    assert spectrum_summary(dense, 0.0) == spectrum_summary(dense, 0.0)


def test_rounded_is_json_ready():
    data = {"a": np.float64(1.23456789), "b": [np.int64(3), np.bool_(True), float("nan")], 1: (0.1 + 0.2,)}
    assert _rounded(data) == {"a": 1.23457, "b": [3, True, None], "1": [0.3]}

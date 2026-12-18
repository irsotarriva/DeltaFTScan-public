"""Per-tensor fingerprints: identity, spectra, noise edge, vectors, embedding rows."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deltaftscan.delta import linalg
from deltaftscan.delta.fingerprint import (
    effective_rank,
    find_row_outliers,
    fingerprint_pair,
    round_sig,
    rounded,
    stable_rank,
)
from deltaftscan.delta.stream import open_stream
from deltaftscan.delta.thresholds import EDGE_SAFETY, GRAM_REL_FLOOR
from deltaftscan.io import open_source
from tests.toy.gguf_writer import GGUFTensor, write_gguf
from tests.toy.safetensors_writer import write_safetensors
from deltaftscan.io.source import Role
from tests.toy import derive
from tests.toy.models import toy_gguf_metadata
from tests.unit.delta.conftest import write_model

EMBED = "model.embed_tokens.weight"
Q0 = "model.layers.0.self_attn.q_proj.weight"
DOWN1 = "model.layers.1.mlp.down_proj.weight"

SHAPES = [(32, 64), (64, 64), (64, 192), (192, 64), (512, 64), (256, 1024), (1024, 1024)]


def one_tensor_pair(tmp_path, base: np.ndarray, ft: np.ndarray, ft_dtype: str, **kwargs):
    """Fingerprint of a single free-standing matrix: base as F32 safetensors, the
    derivative as F32 / BF16 / F16 safetensors or as a Q8_0 GGUF."""
    b = write_safetensors(tmp_path / "base.safetensors", {"w": base}, dtype="F32")
    if ft_dtype == "Q8_0":
        f = write_gguf(tmp_path / "ft.gguf", toy_gguf_metadata(), [GGUFTensor("w", ft, "Q8_0")])
    else:
        f = write_safetensors(tmp_path / "ft.safetensors", {"w": ft}, dtype=ft_dtype)
    with open_source(b) as bs, open_source(f) as fs:
        return fingerprint_pair(open_stream(bs, fs, **kwargs).pair("w"))


def gaussian(shape, seed, scale=0.02) -> np.ndarray:
    return (scale * np.random.default_rng([seed, *shape]).standard_normal(shape)).astype(np.float32)


# ---------------------------------------------------------------------- identity


def test_bit_identical_and_value_identical(analyze, base_weights):
    same = analyze(base_weights, ft="gguf-f32")  # same float32 bytes in another container
    assert {fp.identical for fp in same.tensors} == {"bit"}
    assert all(fp.base_sha256 == fp.ft_sha256 and len(fp.base_sha256) == 64 for fp in same.tensors)
    assert all(fp.delta_norm == 0 and fp.rel_norm == 0 for fp in same.tensors)

    # weights that are exact in bf16, stored as bf16 and as f32: other bytes, same values
    exact = {k: (np.round(v * 2048) / 2048 if v.ndim > 1 else np.round(v * 64) / 64) for k, v in base_weights.items()}
    exact = {k: v.astype(np.float32) for k, v in exact.items()}
    value = analyze(exact, ft="f32", base="bf16", base_weights_=exact)
    assert {fp.identical for fp in value.tensors} == {"value"}
    assert all(fp.base_sha256 != fp.ft_sha256 for fp in value.tensors)
    assert value.stack.label == "identical" and value.flags == []


# -------------------------------------------------------------------- noise edge


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", ["Q8_0", "BF16", "F16"])
def test_pure_rounding_noise_has_nothing_above_the_edge(tmp_path, shape, dtype):
    w = gaussian(shape, seed=1)
    fp = one_tensor_pair(tmp_path, w, w, dtype)
    assert fp.identical == "no" and fp.n_above_edge == 0
    assert fp.singular_values.size == min(shape)
    assert fp.singular_values[0] < fp.noise.edge  # even without the safety factor
    assert 0.93 < fp.noise_ratio < 1.07
    assert fp.exact is not None and fp.exact.direction == "base->ft" and fp.exact.share == 1.0
    assert fp.left.shape == (shape[0], 0) and fp.right.shape == (shape[1], 0)
    assert fp.effective_rank > 0.6 * min(shape)  # flat spectrum


@pytest.mark.parametrize("shape", SHAPES)
def test_random_matrices_stay_below_the_edge_with_its_safety_factor(shape):
    m, n = shape
    for seed in range(3):
        rng = np.random.default_rng([seed, m, n])
        for sample in (rng.standard_normal(shape), rng.uniform(-math.sqrt(3), math.sqrt(3), shape)):
            top = np.sqrt(linalg.eigenvalues_desc(linalg.gram(sample, "right" if n <= m else "left"))[0])
            assert top < EDGE_SAFETY * (math.sqrt(m) + math.sqrt(n))


def test_unequal_block_scales_raise_the_edge(tmp_path):
    # A few rows a hundred times larger than the rest: their Q8_0 blocks are coarse,
    # the noise is concentrated there, and the equal-variance edge would be exceeded.
    w = gaussian((256, 256), seed=2)
    w[:4] *= 100
    fp = one_tensor_pair(tmp_path, w, w, "Q8_0")
    assert fp.singular_values[0] > EDGE_SAFETY * fp.noise.nominal_edge
    assert fp.n_above_nominal_edge > 0
    assert fp.n_above_edge == 0 and fp.singular_values[0] < fp.noise.edge


# ----------------------------------------------------------------------- spectra


def planted(shape, rank, seed, top):
    rng = np.random.default_rng([seed, 99])
    u, _ = np.linalg.qr(rng.standard_normal((shape[0], rank)))
    v, _ = np.linalg.qr(rng.standard_normal((shape[1], rank)))
    s = top * np.linspace(1.0, 0.5, rank)
    return (u * s) @ v.T


@pytest.mark.parametrize("shape", [(64, 192), (192, 64), (512, 512)])
def test_planted_components_are_counted_and_recovered(tmp_path, shape):
    w = gaussian(shape, seed=3)
    noise_only = one_tensor_pair(tmp_path, w, w, "Q8_0")
    spikes = planted(shape, 3, seed=4, top=8 * noise_only.noise.edge)
    ft = (w + spikes).astype(np.float32)
    fp = one_tensor_pair(tmp_path, w, ft, "Q8_0")
    assert fp.n_above_edge == 3 and fp.head_sv.size == 3 and fp.head_converged
    assert fp.exact.share < 0.9

    delta = one_tensor_pair(tmp_path, w, ft, "Q8_0").left @ np.diag(fp.head_sv) @ fp.right.T
    # reference: the actual delta of the stored files
    b = tmp_path / "base.safetensors"
    f = tmp_path / "ft.gguf"
    with open_source(b) as bs, open_source(f) as fs:
        true_delta = (fs.load("w") - bs.load("w")).astype(np.float64)
    u, s, vt = np.linalg.svd(true_delta, full_matrices=False)
    assert np.allclose(fp.singular_values, s, rtol=1e-6, atol=1e-9 * s[0])
    assert np.allclose(delta, (u[:, :3] * s[:3]) @ vt[:3], atol=1e-5 * s[0])
    # sign convention: largest entry of each right vector is positive
    for j in range(3):
        assert fp.right[np.argmax(np.abs(fp.right[:, j])), j] > 0
        assert abs(float(fp.right[:, j] @ vt[j])) > 0.9999
        assert float(fp.left[:, j] @ u[:, j]) * float(fp.right[:, j] @ vt[j]) > 0.9999
    assert fp.stable_rank == pytest.approx(float((s**2).sum() / s[0] ** 2))


def test_exact_delta_gives_the_numerical_rank(tmp_path):
    w = gaussian((192, 64), seed=5)
    for rank in (1, 5, 16):
        low = planted((192, 64), rank, seed=rank, top=0.05)
        fp = one_tensor_pair(tmp_path, w, (w.astype(np.float64) + low).astype(np.float32), "F32")
        assert fp.n_above_edge == rank
        assert fp.singular_values[rank] < GRAM_REL_FLOOR * fp.singular_values[0]
        assert fp.exact is None  # both sides float32: no rounding relation to test
        assert fp.sv_threshold == pytest.approx(GRAM_REL_FLOOR * fp.singular_values[0])
        assert fp.noise_ratio > 1e4


def test_rank_measures():
    assert effective_rank(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert effective_rank(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert effective_rank(np.zeros(3)) == 0.0
    assert stable_rank(np.array([2.0, 1.0, 1.0])) == pytest.approx(1.5)
    assert stable_rank(np.zeros(2)) == 0.0


def test_gram_side_and_roles(analyze, base_weights):
    ft = derive.dense_noise(base_weights, 0.02)
    report = analyze(ft, ft="q8")
    sides = {fp.name: fp.gram_side for fp in report.tensors}
    assert sides[EMBED] == "right"  # rows live in the residual stream
    assert sides[DOWN1] == "left" and sides["model.layers.0.self_attn.o_proj.weight"] == "left"
    assert sides["model.layers.0.mlp.gate_proj.weight"] == "right"  # 192 x 64: smaller Gram
    assert sides["model.layers.0.self_attn.k_proj.weight"] == "left"  # 32 x 64
    assert sides["model.norm.weight"] is None
    assert report.tensor(EMBED).role == Role.EMBED
    # the pooled covariance matrices do not stay on the fingerprints
    assert all(fp.writer_gram_tail is None for fp in report.tensors)


def test_chunked_embedding_equals_whole(tmp_path, base_weights):
    ft = derive.shift_embedding_rows(derive.abliterate(base_weights, derive.random_direction(64, 2), 1.0), [7, 300])
    base_path = write_model(tmp_path, "base", base_weights, "bf16")
    ft_path = write_model(tmp_path, "ft", ft, "q8")
    with open_source(base_path) as b, open_source(ft_path) as f:
        whole = fingerprint_pair(open_stream(b, f).pair(EMBED))
        pair = open_stream(b, f, max_elements=64 * 37).pair(EMBED)
        assert pair.chunked
        parts = fingerprint_pair(pair)
    assert np.allclose(parts.singular_values, whole.singular_values, rtol=1e-9)
    assert parts.delta_energy == pytest.approx(whole.delta_energy, rel=1e-12)
    assert parts.noise.energy == pytest.approx(whole.noise.energy, rel=1e-12)
    assert parts.noise.edge == pytest.approx(whole.noise.edge, rel=1e-12)
    assert (parts.exact.blocks, parts.exact.reproduced) == (whole.exact.blocks, whole.exact.reproduced)
    assert parts.n_above_edge == whole.n_above_edge >= 1
    assert [r.row for r in parts.row_outliers] == [r.row for r in whole.row_outliers]
    assert np.allclose(parts.left, whole.left, atol=1e-5) and np.allclose(parts.right, whole.right, atol=1e-5)
    assert parts.left.shape[0] == 512


# ---------------------------------------------------------------- embedding rows


def test_find_row_outliers():
    rng = np.random.default_rng(0)
    noise_var = np.full(1000, 4.0)
    norms = 2.0 * (1 + 0.02 * rng.standard_normal(1000))
    assert find_row_outliers(norms, noise_var) == ([], 0)
    norms[[10, 500]] = [40.0, 9.0]
    rows, count = find_row_outliers(norms, noise_var)
    assert count == 2 and [r.row for r in rows] == [10, 500]
    assert rows[0].noise_ratio == pytest.approx(20.0) and rows[0].z > 100
    # a row merely twice its noise is not listed, whatever its z-score
    norms[500] = 4.5
    assert [r.row for r in find_row_outliers(norms, noise_var)[0]] == [10]
    # exact case: everything zero except two rows, no noise predicted for the rest
    exact = np.zeros(100)
    exact[[3, 4]] = [1.0, 2.0]
    rows, count = find_row_outliers(exact, np.zeros(100))
    assert count == 2 and [r.row for r in rows] == [4, 3]
    assert all(math.isfinite(r.z) and math.isfinite(r.noise_ratio) for r in rows)


def test_half_normal_row_profile_is_not_an_outlier_set():
    # the row profile an abliteration leaves on a large embedding: |N(0,1)| per row
    profile = np.abs(np.random.default_rng(1).standard_normal(150_000))
    assert find_row_outliers(profile, np.full(150_000, 1e-6)) == ([], 0)


# ------------------------------------------------------------------------ linalg


def test_subspace_iteration_matches_eigh():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((400, 400)))
    values = np.concatenate([[50.0, 30.0, 30.0 - 1e-3, 12.0, 6.0], rng.uniform(0, 1, 395)])
    g = (q * values) @ q.T
    w = linalg.eigenvalues_desc(g)
    assert np.allclose(w[:5], [50.0, 30.0, 30.0 - 1e-3, 12.0, 6.0])
    vectors, theta, converged = linalg.top_eigenvectors(g, 5)
    assert converged and np.allclose(theta, w[:5], rtol=1e-10)
    assert np.allclose(vectors.T @ vectors, np.eye(5), atol=1e-10)
    assert np.allclose(vectors.T @ g @ vectors, np.diag(theta), atol=1e-7)
    assert abs(float(vectors[:, 0] @ q[:, 0])) > 1 - 1e-10
    # deterministic: the same call gives the same bits
    again, _, _ = linalg.top_eigenvectors(g, 5)
    assert np.array_equal(vectors, again)
    # small problems take the direct route
    small, theta_small, ok = linalg.top_eigenvectors(g[:20, :20], 3)
    assert ok and small.shape == (20, 3)
    empty, _, _ = linalg.top_eigenvectors(g, 0)
    assert empty.shape == (400, 0)


def test_subspace_iteration_without_a_gap_still_gives_an_orthonormal_block(monkeypatch):
    monkeypatch.setattr(linalg, "SUBSPACE_MAX_ITER", 3)
    rng = np.random.default_rng(1)
    a = rng.standard_normal((300, 300))
    g = a.T @ a
    vectors, theta, converged = linalg.top_eigenvectors(g, 10)
    assert not converged
    assert np.allclose(vectors.T @ vectors, np.eye(10), atol=1e-10)
    assert np.allclose(vectors.T @ g @ vectors, np.diag(theta), atol=1e-8 * theta[0])
    assert np.all(theta <= linalg.eigenvalues_desc(g)[:10] * (1 + 1e-12))  # Ritz values are lower bounds


def test_fix_signs():
    right = np.array([[0.1, -0.9], [-0.8, 0.2]])
    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    linalg.fix_signs(right, left)
    assert right.tolist() == [[-0.1, 0.9], [0.8, -0.2]]
    assert left.tolist() == [[-1.0, -2.0], [-3.0, -4.0]]


def test_backend_guard():
    assert linalg.get_backend() == "numpy"
    with pytest.raises(ValueError):
        linalg.set_backend("cupy")
    if not linalg.torch_available():
        with pytest.raises(ValueError):
            linalg.set_backend("torch")
    assert linalg.get_backend() == "numpy"


# ---------------------------------------------------------------------- rounding


def test_round_sig_and_rounded():
    assert round_sig(123456.789) == 123457.0
    assert round_sig(1.23456789e-9) == 1.23457e-09
    assert round_sig(0.0) == 0.0 and round_sig(-2.5) == -2.5
    data = {"a": np.float64(1 / 3), "b": [float("inf"), float("nan"), 2], "c": np.int64(3), "d": None, "e": "x"}
    assert rounded(data) == {"a": 0.333333, "b": [None, None, 2], "c": 3, "d": None, "e": "x"}
    assert rounded(np.array([1.0000001, 2.0])) == [1.0, 2.0]
    with pytest.raises(TypeError):
        rounded({"x": object()})


def test_nonfinite_values_are_reported_not_analysed(analyze, base_weights):
    ft = dict(base_weights)
    bad = ft[Q0].copy()
    bad[3, 3] = np.nan
    ft[Q0] = bad
    report = analyze(ft, ft="f32")
    assert report.tensor(Q0).status == "nonfinite"
    assert [f.id for f in report.findings if f.severity.value == "flag"] == ["delta.nonfinite"]
    assert sum(fp.identical == "bit" for fp in report.tensors) == 23

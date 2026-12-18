"""The reference merge builders in tests/toy/merges.py do what their docstring says."""

from __future__ import annotations

import numpy as np

from tests.toy import merges as M

NAME = "model.layers.0.mlp.up_proj.weight"


def _pair(shape=(8, 16), seed=0):
    rng = np.random.default_rng(seed)
    base = {NAME: rng.standard_normal(shape).astype(np.float32)}
    p1 = {NAME: (base[NAME] + 0.1 * rng.standard_normal(shape)).astype(np.float32)}
    p2 = {NAME: (base[NAME] + 0.1 * rng.standard_normal(shape)).astype(np.float32)}
    return base, p1, p2


def test_linear_normalises_weights():
    _, p1, p2 = _pair()
    out = M.merge_linear([p1, p2], [3.0, 1.0])
    np.testing.assert_allclose(out[NAME], 0.75 * p1[NAME] + 0.25 * p2[NAME], rtol=1e-6)
    raw = M.merge_linear([p1, p2], [3.0, 1.0], normalize=False)
    np.testing.assert_allclose(raw[NAME], 3.0 * p1[NAME] + p2[NAME], rtol=1e-6)


def test_task_arithmetic_weights_need_not_sum_to_one():
    base, p1, p2 = _pair()
    out = M.merge_task_arithmetic(base, [p1, p2], [0.8, 0.7])
    want = base[NAME] + 0.8 * (p1[NAME] - base[NAME]) + 0.7 * (p2[NAME] - base[NAME])
    np.testing.assert_allclose(out[NAME], want, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(M.merge_task_arithmetic(base, [p1, p2], [0.0, 0.0])[NAME], base[NAME])


def test_slerp_endpoints_and_arc():
    rng = np.random.default_rng(1)
    v0, v1 = rng.standard_normal(64), rng.standard_normal(64)
    np.testing.assert_allclose(M.slerp_tensor(0.0, v0, v1), v0, atol=1e-12)
    np.testing.assert_allclose(M.slerp_tensor(1.0, v0, v1), v1, atol=1e-12)
    u0, u1 = v0 / np.linalg.norm(v0), v1 / np.linalg.norm(v1)
    mid = M.slerp_tensor(0.3, u0, u1)
    assert abs(np.linalg.norm(mid) - 1.0) < 1e-12  # stays on the unit sphere
    theta = np.arccos(u0 @ u1)
    assert abs(np.arccos(mid @ u0) - 0.3 * theta) < 1e-9


def test_slerp_falls_back_to_linear_for_nearly_parallel_tensors():
    rng = np.random.default_rng(2)
    v0 = rng.standard_normal(64)
    v1 = v0 + 1e-3 * rng.standard_normal(64)
    np.testing.assert_allclose(M.slerp_tensor(0.3, v0, v1), 0.7 * v0 + 0.3 * v1, atol=1e-15)


def test_ties_hand_example():
    base = {NAME: np.zeros((1, 4), dtype=np.float32)}
    p1 = {NAME: np.array([[4.0, -3.0, 0.2, 1.0]], dtype=np.float32)}
    p2 = {NAME: np.array([[-1.0, -5.0, 3.0, 0.1]], dtype=np.float32)}
    # density 0.5 keeps the two largest magnitudes: p1 -> [4, -3, 0, 0], p2 -> [0, -5, 3, 0]
    out = M.merge_ties(base, [p1, p2], [1.0, 1.0], [0.5, 0.5])[NAME]
    np.testing.assert_allclose(out, [[4.0, -8.0, 3.0, 0.0]])
    norm = M.merge_ties(base, [p1, p2], [1.0, 3.0], [0.5, 0.5], normalize=True)[NAME]
    np.testing.assert_allclose(norm, [[4.0, (-3.0 - 15.0) / 4.0, 3.0, 0.0]])
    # density 1: element 0 has a sign conflict, the larger weighted value wins alone
    full = M.merge_ties(base, [p1, p2], [1.0, 1.0], [1.0, 1.0])[NAME]
    np.testing.assert_allclose(full, [[4.0, -8.0, 3.2, 1.1]], rtol=1e-6)


def test_ties_trim_keeps_density_fraction():
    rng = np.random.default_rng(3)
    tau = rng.standard_normal((64, 64))
    kept = M.trim_by_magnitude(tau, 0.3)
    assert np.count_nonzero(kept) == int(0.3 * tau.size)
    assert np.abs(kept[kept != 0]).min() >= np.abs(tau[kept == 0]).max()


def test_dare_drops_and_rescales():
    base, p1, p2 = _pair((64, 64))
    out = M.merge_dare(base, [p1], [1.0], [0.25], seed=7)[NAME]
    delta = out.astype(np.float64) - base[NAME]
    tau = p1[NAME].astype(np.float64) - base[NAME]
    kept = np.abs(delta) > 1e-7
    assert abs(kept.mean() - 0.25) < 0.03
    np.testing.assert_allclose(delta[kept], 4.0 * tau[kept], rtol=1e-3, atol=1e-6)
    again = M.merge_dare(base, [p1], [1.0], [0.25], seed=7)[NAME]
    np.testing.assert_array_equal(out, again)
    assert not np.array_equal(out, M.merge_dare(base, [p1], [1.0], [0.25], seed=8)[NAME])


def test_passthrough_renumbers_blocks():
    a = {"model.embed_tokens.weight": np.ones((2, 2)), "model.layers.0.w": np.full((1,), 10.0), "model.layers.1.w": np.full((1,), 11.0)}
    b = {"model.embed_tokens.weight": np.zeros((2, 2)), "model.layers.0.w": np.full((1,), 20.0), "model.layers.1.w": np.full((1,), 21.0)}
    out = M.merge_passthrough([(a, 0, 2), (b, 1, 2), (a, 0, 1)])
    assert [float(out[f"model.layers.{i}.w"][0]) for i in range(4)] == [10.0, 11.0, 21.0, 10.0]
    np.testing.assert_array_equal(out["model.embed_tokens.weight"], a["model.embed_tokens.weight"])


def test_layer_gradient_interpolates_anchors():
    g = M.layer_gradient([0.0, 1.0], 5)
    assert [g(f"model.layers.{i}.x") for i in range(5)] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert g("model.norm.weight") == 0.5


def test_builders_run_on_2048_wide_matrices():
    base, p1, p2 = _pair((2048, 256), seed=4)
    ties = M.merge_ties(base, [p1, p2], [0.5, 0.5], [0.5, 0.5])[NAME]
    unchanged = np.mean(ties == base[NAME])
    assert 0.2 < unchanged < 0.3  # both parents trimmed in about a quarter of the elements
    dare = M.merge_dare(base, [p1, p2], [0.5, 0.5], [0.5, 0.5], sign_consensus=True)[NAME]
    assert dare.shape == (2048, 256) and dare.dtype == np.float32
    assert M.merge_slerp(p1, p2, 0.5)[NAME].shape == (2048, 256)

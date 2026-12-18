"""The per-matrix projection form of the abliteration detector: directions that differ
between layers, variable strengths, multiple directions and input-side projections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from deltaftscan.delta.recipes.abliteration import FORM_PER_MATRIX, FORM_SHARED
from deltaftscan.io.source import Role
from tests.toy import derive, transforms

D_MODEL = 64


@dataclass(frozen=True)
class ProjectionStep:
    seed: int
    n_layers: int
    k: int = 1
    drift_cos: float = 1.0
    strength_lo: float = 1.0
    strength_hi: float = 1.0
    attn_o_side: str = "output"
    include_embedding: bool = False

    def directions(self, layer: int, dim: int) -> np.ndarray:
        directions = transforms.orthonormal_directions(dim, self.k, self.seed)
        if self.drift_cos < 1.0:
            for step in range(layer):
                directions = transforms.drifted_directions(directions, self.drift_cos, self.seed, step)
        return directions

    def strength(self, layer: int) -> float:
        phase = np.pi * (layer + 0.5) / self.n_layers
        return self.strength_lo + (self.strength_hi - self.strength_lo) * float(np.sin(phase))


def project(weights: dict[str, np.ndarray], step: ProjectionStep) -> dict[str, np.ndarray]:
    """Create a fixture with seeded projections in the toy matrices."""
    out = dict(weights)
    for layer in range(step.n_layers):
        for role in ("attn_o", "mlp_down"):
            name = derive.tensor_name(layer, role)
            values = weights[name]
            strength = step.strength(layer)
            if role == "attn_o" and step.attn_o_side == "input":
                out[name] = transforms.project_out_input_many(values, step.directions(layer, values.shape[1]), strength)
            else:
                out[name] = transforms.project_out_many(values, step.directions(layer, values.shape[0]), strength)
    if step.include_embedding:
        name = derive.EMBEDDING
        values = weights[name]
        out[name] = transforms.project_out_input_many(values, step.directions(0, values.shape[1]), step.strength_lo)
    return out


def step_of(report):
    (step,) = [s for s in report.stack.steps if s.recipe.name == "abliteration"]
    return step.recipe


@pytest.mark.parametrize("encoding", ["f32", "bf16", "q8"])
def test_direction_that_differs_per_layer_is_fitted_per_matrix(analyze, base_weights, encoding):
    spec = ProjectionStep(5, 2, drift_cos=0.6, strength_lo=0.5, strength_hi=1.8)
    report = analyze(project(base_weights, spec), ft=encoding)
    fit = step_of(report)
    p = fit.parameters
    assert fit.fit == "yes" and p["form"] == FORM_PER_MATRIX
    assert p["matrices_detected"] == p["matrices_total"] == 4 and not p["embedding_detected"]
    assert p["side_counts"] == {"output": 4} and p["directions_per_matrix_counts"] == {"1": 4}
    for layer in range(2):
        for role in ("attn_o", "mlp_down"):
            name = derive.tensor_name(layer, role)
            assert p["strengths"][name][0] == pytest.approx(spec.strength(layer), abs=0.02), name
    # neighbouring layers: cos 0.6, so the overlap (cos squared) is 0.36; one layer: the same
    assert p["direction_similarity"]["adjacent_layers"]["median"] == pytest.approx(0.36, abs=0.02)
    assert p["direction_similarity"]["same_layer_other_role"]["median"] > 0.99
    assert p["explained_fraction"] > 0.99
    assert report.flags == [] and report.stack.unexplained_fraction < 1e-6
    assert report.stack.reconstructed_fraction == pytest.approx(1.0, abs=1e-6)


def test_projection_on_the_input_side_of_attn_o_is_reported_as_such(analyze, base_weights):
    spec = ProjectionStep(6, 2, drift_cos=0.8, strength_lo=1.0, strength_hi=1.5, attn_o_side="input")
    report = analyze(project(base_weights, spec), ft="q8")
    fit = step_of(report)
    p = fit.parameters
    assert fit.fit == "yes" and p["form"] == FORM_PER_MATRIX
    assert p["side_counts"] == {"input": 2, "output": 2}
    for layer in range(2):
        assert p["side"][derive.tensor_name(layer, "attn_o")] == "input"
        assert p["side"][derive.tensor_name(layer, "mlp_down")] == "output"
    assert any("input side" in note for note in fit.notes)
    assert report.flags == []


def test_two_directions_per_layer(analyze, base_weights):
    spec = ProjectionStep(7, 2, k=2, drift_cos=0.5, strength_lo=1.0, strength_hi=1.0)
    report = analyze(project(base_weights, spec))
    fit = step_of(report)
    p = fit.parameters
    assert fit.fit == "yes" and p["form"] == FORM_PER_MATRIX
    assert p["directions_per_matrix_counts"] == {"2": 4}
    assert "directions" not in fit.to_json()["parameters"]
    for layer in range(2):
        assert p["strengths"][derive.tensor_name(layer, "mlp_down")] == pytest.approx([1.0, 1.0], abs=1e-3)
    assert report.flags == [] and report.stack.unexplained_fraction < 1e-6


def test_one_shared_direction_keeps_the_shared_form(analyze, base_weights):
    report = analyze(derive.abliterate(base_weights, derive.random_direction(D_MODEL, 1), strength=1.4), ft="q8")
    fit = step_of(report)
    assert fit.fit == "yes" and fit.parameters["form"] == FORM_SHARED
    assert fit.parameters["alpha_mean"] == pytest.approx(1.4, abs=0.02)


def test_three_shared_directions_are_three_shared_steps(analyze, base_weights):
    spec = ProjectionStep(8, 2, k=3, include_embedding=True)
    report = analyze(project(base_weights, spec))
    steps = [s.recipe for s in report.stack.steps if s.recipe.name == "abliteration"]
    assert len(steps) == 3 and all(s.fit == "yes" and s.parameters["form"] == FORM_SHARED for s in steps)
    assert all("direction" not in s.to_json()["parameters"] for s in steps)
    assert report.stack.reconstructed_fraction == pytest.approx(1.0, abs=1e-6)
    assert report.flags == []


def test_low_rank_changes_unrelated_to_the_base_are_not_projections(analyze, base_weights):
    """A rank-1 change with random factors in every residual-writing matrix has the
    rank of a projection and none of its form."""
    ft = derive.merged_lora(base_weights, 1, roles=("attn_o", "mlp_down"), scale=0.03, seed=3)
    report = analyze(ft, ft="q8")
    assert [s.recipe.name for s in report.stack.steps] == ["lora", "quantization"]
    ft = dict(base_weights)
    for layer in range(2):
        name = derive.tensor_name(layer, "mlp_down")
        ft[name] = transforms.add_rank1(base_weights[name], name, 0.03, seed=4)
    report = analyze(ft)
    assert "abliteration" not in [s.recipe.name for s in report.stack.steps]


def test_base_products(analyze, base_weights, tmp_path):
    from deltaftscan.delta.recipes.base import ResidualModel
    from deltaftscan.io import open_source
    from tests.unit.delta.conftest import write_model

    base = write_model(tmp_path, "b", base_weights, "f32")
    name = derive.tensor_name(1, "mlp_down")
    rng = np.random.default_rng(0)
    w = base_weights[name].astype(np.float64)
    u, v = rng.standard_normal((w.shape[0], 2)), rng.standard_normal((w.shape[1], 3))
    with open_source(base) as source:
        model = ResidualModel([], source)
        wtu, wv = model.base_products({name: (u, v)})[name]
    assert np.allclose(wtu, w.T @ u, rtol=1e-4, atol=1e-5) and np.allclose(wv, w @ v, rtol=1e-4, atol=1e-5)


def test_tied_output_matrix_stored_twice_is_compared_once(analyze, base_weights):
    """Base and derivative both store ``lm_head.weight`` as a byte copy of the
    embedding (as the official Qwen3 safetensors do). The embedding's delta must not
    come back a second time as an unexplained residual of the output matrix."""
    base = {k: _bf16(v) for k, v in base_weights.items()}
    ft = derive.abliterate(base, derive.random_direction(D_MODEL, 1))
    base["lm_head.weight"] = base[derive.EMBEDDING]
    ft["lm_head.weight"] = ft[derive.EMBEDDING]
    report = analyze(ft, ft="bf16", base="bf16", base_weights_=base)
    assert [s.recipe.name for s in report.stack.steps] == ["abliteration", "float_rounding"]
    assert report.flags == [] and report.stack.unexplained_fraction == 0.0
    (skipped,) = report.skipped
    assert skipped.name == "lm_head.weight" and skipped.reason == "tied_duplicate"
    assert "lm_head.weight" not in [fp.name for fp in report.tensors]
    # an output matrix that is not a copy of the embedding is still compared
    ft["lm_head.weight"] = transforms.add_dense_noise(ft[derive.EMBEDDING], "lm_head.weight", 0.01, seed=2)
    report = analyze(ft, ft="bf16", base="bf16", base_weights_=base)
    assert "lm_head.weight" in [fp.name for fp in report.tensors] and report.skipped == []


def test_residue_coupled_to_a_fitted_component_counts_as_rounding():
    """``TensorState.at_floor``: after a fit, small residual components within the
    floor energy are rounding; without a fit, or above the tolerance, they are not."""
    from deltaftscan.delta.fingerprint import TensorFingerprint
    from deltaftscan.delta.noise import NoiseEstimate
    from deltaftscan.delta.recipes.base import TensorState
    from deltaftscan.delta.thresholds import ROUNDING_COUPLED_EDGE

    def state(second: float) -> TensorState:
        sv = np.array([5.0, second])
        fp = TensorFingerprint(
            name="t", role=Role.MLP_DOWN, layer=0, shape=(64, 128), base_dtype="BF16", ft_dtype="BF16", identical="no",
            status="ok", base_sha256="", ft_sha256="", base_energy=100.0, delta_energy=float((sv**2).sum()),
            noise=NoiseEstimate(energy=40.0, rows=64, cols=128, row_var_max=0.3, col_var_max=0.3),
            singular_values=sv, sv_threshold=1.0, n_above_edge=2,
            left=np.eye(64, 2, dtype=np.float32), right=np.eye(128, 2, dtype=np.float32), head_sv=sv,
        )
        return TensorState(fp)

    s = state(2.0)
    assert not s.at_floor()
    s.subtract_top(1)
    assert s.fitted and s.rank_above() == 1 and s.at_floor()  # 2.0 thresholds, energy within the floor
    s = state(ROUNDING_COUPLED_EDGE + 0.5)
    s.subtract_top(1)
    assert not s.at_floor()
    s = state(2.0)
    s.core[0, 0] = 0.0  # the same residual without any fit
    assert not s.fitted and not s.at_floor()


def test_exactly_reproduced_means_every_block():
    """Three changed rows of the real embedding are 192 of 9.7 million blocks; a
    tolerance of 0.01 % called that tensor exactly reproduced."""
    from deltaftscan.delta.fingerprint import ExactTest

    assert ExactTest("base->ft", "Q8_0", 9_723_904, 9_723_904).passed
    assert not ExactTest("base->ft", "Q8_0", 9_723_904, 9_723_712).passed
    assert not ExactTest("base->ft", "Q8_0", 9_723_904, 9_723_903).passed


def _bf16(w: np.ndarray) -> np.ndarray:
    from deltaftscan.io import quant

    return quant.dequantize(quant.quantize(np.ascontiguousarray(w, dtype=np.float32), "BF16"), "BF16").reshape(w.shape)


def test_f32_derivative_with_values_on_the_bf16_grid_gets_the_bf16_noise_floor(analyze, base_weights):
    """As in the published model: weights changed in bf16, saved as F32. The rounding
    of the result is bf16 rounding, not float32 dust, and must not end up as an
    unexplained residual."""
    from deltaftscan.delta.noise import effective_float_dtype

    base = {k: _bf16(v) for k, v in base_weights.items()}
    spec = ProjectionStep(9, 2, drift_cos=0.7, strength_lo=0.8, strength_hi=1.6, attn_o_side="input")
    exact = project(base, spec)
    ft = {k: _bf16(v) for k, v in exact.items()}
    name = derive.tensor_name(0, "mlp_down")
    assert effective_float_dtype(ft[name], "F32") == "BF16"
    assert effective_float_dtype(exact[name], "F32") == "F32"
    assert effective_float_dtype(ft[name], "BF16") == "BF16"
    report = analyze(ft, ft="f32", base="bf16", base_weights_=base)
    assert [s.recipe.name for s in report.stack.steps] == ["abliteration", "float_rounding"]
    fit = step_of(report)
    assert fit.fit == "yes" and fit.parameters["form"] == FORM_PER_MATRIX
    assert fit.parameters["side_counts"] == {"input": 2, "output": 2}
    assert report.flags == [] and report.stack.unexplained_fraction == 0.0
    fp = report.tensor(name)
    assert fp.n_above_edge == 1
    assert 0.5 < fp.noise_norm / np.linalg.norm(ft[name] - exact[name]) < 2.0

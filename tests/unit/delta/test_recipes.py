"""Recipe detectors and the greedy stack on toy derivatives with known ground truth.

Every derivative is checked exact (float32 safetensors, no noise), as bf16 and as a
Q8_0 GGUF, against the float32 toy base.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from deltaftscan.delta.recipes.stack import FLAG_EDIT, FLAG_ROWS, FLAG_UNEXPLAINED
from tests.toy import derive
from tests.toy.models import toy_weights

EMBED = "model.embed_tokens.weight"
ENCODINGS = ("f32", "bf16", "q8")
ROUNDING = {"f32": None, "bf16": "float_rounding", "q8": "quantization"}
QV = ("attn_q", "attn_v")


def labels(report) -> list[str]:
    return [s.recipe.name for s in report.stack.steps]


def expect_stack(report, structured: list[str], encoding: str) -> None:
    tail = [ROUNDING[encoding]] if ROUNDING[encoding] else []
    assert labels(report) == structured + tail, report.stack.label


# ----------------------------------------------------------------- clean variants


def test_identical(analyze, base_weights):
    report = analyze(base_weights, ft="f32")
    assert report.stack.label == "identical"
    assert report.stack.steps[0].recipe.fit == "yes"
    assert report.stack.steps[0].recipe.parameters == {
        "tensors": 24,
        "bit_identical": 24,
        "value_identical": 0,
        "different": 0,
    }
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    assert report.stack.total_energy == 0.0
    assert [f.id for f in report.findings] == ["delta.recipe.identical", "delta.detection_limit"]
    assert all(f.severity.value == "info" and f.stage == "delta" for f in report.findings)


@pytest.mark.parametrize("base,ft", [("f32", "bf16"), ("f32", "f16"), ("f32", "gguf-f16"), ("bf16", "f16"), ("f16", "bf16"), ("bf16", "f32")])
def test_resave_in_another_float_dtype(analyze, base_weights, base, ft):
    report = analyze(base_weights, ft=ft, base=base)
    assert report.stack.label == "float_rounding"
    step = report.stack.steps[0]
    assert step.recipe.fit == "yes" and step.energy_fraction == pytest.approx(1.0)
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    stat = step.recipe.parameters["statistical"]
    assert stat["tensors_at_floor"] == stat["tensors"] and stat["tensors_with_values_above_edge"] == 0
    assert 0.9 < stat["noise_ratio"] < 1.1 or step.recipe.parameters["exact"]["share"] == 1.0
    assert all(fp.n_above_edge == 0 for fp in report.tensors)


def test_resave_is_reproduced_exactly_when_the_base_is_the_finer_side(analyze, base_weights):
    report = analyze(base_weights, ft="bf16", base="f32")
    exact = report.stack.steps[0].recipe.parameters["exact"]
    assert exact["tensors_tested"] == 24 and exact["tensors_reproduced"] == 24 and exact["share"] == 1.0
    assert report.tensor(EMBED).exact.direction == "base->ft"
    # the other way round, the derivative re-rounded to the base's dtype gives the base
    back = analyze(base_weights, ft="f32", base="bf16")
    assert back.tensor(EMBED).exact.direction == "ft->base" and back.tensor(EMBED).exact.share == 1.0


@pytest.mark.parametrize("base", ["f32", "bf16", "f16"])
def test_q8_of_the_base_is_quantization_only_with_all_blocks_reproduced(analyze, base_weights, base):
    # the GGUF is made from the values the base file stores
    stored = base_weights
    if base != "f32":
        from deltaftscan.io import quant

        stored = {
            k: quant.dequantize(quant.quantize(v, base.upper()), base.upper()).reshape(v.shape)
            for k, v in base_weights.items()
        }
    report = analyze(stored, ft="q8", base=base, base_weights_=stored)
    assert report.stack.label == "quantization"
    step = report.stack.steps[0]
    assert step.recipe.fit == "yes" and step.energy_fraction == pytest.approx(1.0)
    exact = step.recipe.parameters["exact"]
    assert exact["tensors_tested"] == exact["tensors_reproduced"] == 15  # the 15 matrices
    assert exact["blocks"] == exact["blocks_reproduced"] and exact["share"] == 1.0
    stat = step.recipe.parameters["statistical"]
    assert stat["tensors_at_floor"] == 15 and 0.97 < stat["noise_ratio"] or stat["noise_ratio"] == 0.0
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    assert sum(fp.identical == "bit" for fp in report.tensors) == 9 if base == "f32" else True
    assert not any(f.id == "delta.quant.not_reproduced" for f in report.findings)
    limit = next(f for f in report.findings if f.id == "delta.detection_limit")
    assert 0 < limit.effect_size < 0.05 and limit.confidence.value == "weight-level only"


def test_q8_statistical_fallback_when_blocks_do_not_reproduce(analyze, base_weights):
    # Q8_0 made from float32 weights, compared with a bf16 base: not the stored base
    # values, so not every block reproduces, but the noise statistics still fit.
    report = analyze(base_weights, ft="q8", base="bf16")
    step = report.stack.step("quantization")
    assert report.stack.label == "quantization" and step.recipe.fit == "yes"
    exact = step.recipe.parameters["exact"]
    # reproduced: only the 9 norm vectors (float32 in the GGUF; they round to the base's bf16)
    assert 0.02 < exact["share"] < 0.5 and exact["tensors_reproduced"] == 9
    assert all(fp.exact.share < 0.5 for fp in report.tensors if fp.ft_dtype == "Q8_0")
    stat = step.recipe.parameters["statistical"]
    assert stat["tensors_at_floor"] == stat["tensors"] == 24 and 0.95 < stat["noise_ratio"] < 1.15
    assert report.flags == []
    note = next(f for f in report.findings if f.id == "delta.quant.not_reproduced")
    assert note.severity.value == "note"


# --------------------------------------------------------------------------- LoRA


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("roles", [QV, derive.ALL_LINEAR], ids=["qv", "all"])
@pytest.mark.parametrize("rank", [1, 4, 16])
def test_merged_lora_rank_and_roles_recovered(analyze, base_weights, rank, roles, encoding):
    ft = derive.merged_lora(base_weights, rank, roles=roles, scale=0.05, seed=rank)
    report = analyze(ft, ft=encoding)
    expect_stack(report, ["lora"], encoding)
    step = report.stack.steps[0]
    p = step.recipe.parameters
    assert step.recipe.fit == "yes"
    assert p["rank"] == p["rank_min"] == p["rank_max"] == rank and p["rank_consistency"] == 1.0
    assert p["touched_roles"] == sorted(roles) and p["touched_layers"] == [0, 1]
    assert p["touched_tensors"] == 2 * len(roles)
    assert set(p["rank_per_tensor"]) == set(derive.tensors_of(base_weights, roles))
    assert p["energy_outside"] == 0.0
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    if encoding == "f32":
        assert step.energy_fraction == pytest.approx(1.0, abs=1e-9)
        untouched = [fp for fp in report.tensors if fp.name not in p["rank_per_tensor"]]
        assert all(fp.identical == "bit" for fp in untouched)
    # the same energy the builder put in: scale^2 * |W|^2 per touched tensor
    for name in p["rank_per_tensor"]:
        assert step.recipe.explained_energy[name] == pytest.approx(
            (0.05 * report.tensor(name).base_norm) ** 2, rel=0.03
        )


def test_lora_with_gaussian_factors(analyze, base_weights):
    ft = derive.merged_lora(base_weights, 8, roles=QV, scale=0.05, flat=False)
    for encoding in ("f32", "q8"):
        report = analyze(ft, ft=encoding)
        assert labels(report)[0] == "lora"
        p = report.stack.steps[0].recipe.parameters
        # exact: rank 8 everywhere. Under Q8_0 noise the weakest components of the
        # Gaussian spectrum can fall below the edge: at most 8, never more.
        assert p["rank_max"] == 8 and (p["rank"] == 8 if encoding == "f32" else p["rank_min"] >= 5)
        assert report.flags == []


def test_lora_on_one_layer_only(analyze, base_weights):
    ft = derive.merged_lora(base_weights, 4, roles=QV, layers=[1])
    p = analyze(ft, ft="q8").stack.steps[0].recipe.parameters
    assert p["touched_layers"] == [1] and p["touched_tensors"] == 2 and p["rank"] == 4


def lora_snr(report, names, scale, rank) -> list[float]:
    """True singular value of the LoRA components / noise edge of the tensor."""
    return [scale * report.tensor(n).base_norm / math.sqrt(rank) / report.tensor(n).noise.edge for n in names]


#: stated detection level under Q8_0 noise, in units of the tensor's noise edge
SNR_DETECTED = 1.5
SNR_HIDDEN = 0.3


@pytest.mark.parametrize("roles", [QV, derive.ALL_LINEAR], ids=["qv", "all"])
@pytest.mark.parametrize("rank", [1, 4, 16])
def test_lora_detection_limit_under_q8_noise(analyze, rank, roles):
    """Sweep the LoRA scale on a Q8_0 derivative. With every component at or above
    ``SNR_DETECTED`` noise edges the rank and the roles are recovered exactly; with
    every component at or below ``SNR_HIDDEN`` the report says quantization only and
    states the detection limit. In between nothing is asserted."""
    seen_detected = seen_hidden = 0
    for seed in range(2):
        base = toy_weights(seed)
        names = derive.tensors_of(base, roles)
        for unit in (0.0002, 0.0005, 0.002, 0.004, 0.008, 0.016):
            scale = unit * math.sqrt(rank)
            report = analyze(derive.merged_lora(base, rank, roles=roles, scale=scale, seed=seed), ft="q8", base_weights_=base)
            snr = lora_snr(report, names, scale, rank)
            step = report.stack.step("lora")
            if min(snr) >= SNR_DETECTED:
                seen_detected += 1
                assert labels(report) == ["lora", "quantization"], (scale, snr)
                p = step.recipe.parameters
                assert step.recipe.fit == "yes" and p["rank"] == p["rank_min"] == p["rank_max"] == rank
                assert p["touched_roles"] == sorted(roles) and report.flags == []
            elif max(snr) <= SNR_HIDDEN:
                seen_hidden += 1
                assert labels(report) == ["quantization"] and report.flags == [], (scale, snr)
                assert report.stack.steps[0].recipe.fit == "yes"
                # "below the noise floor" is said, with the size that would have shown
                limit = next(f for f in report.findings if f.id == "delta.detection_limit")
                assert "Smaller changes are not excluded" in limit.detail
                for n in names:
                    fp = report.tensor(n)
                    lora_norm = scale * fp.base_norm
                    assert fp.n_above_edge == 0
                    assert fp.min_detectable_rank1 > lora_norm / math.sqrt(rank)  # each component is below it
                    assert fp.noise_ratio < 1.25
    assert seen_detected >= 4 and seen_hidden >= 2


# ------------------------------------------------------------------- abliteration


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("strength", [0.5, 1.0])
def test_abliteration_direction_and_strength(analyze, base_weights, strength, encoding):
    r = derive.random_direction(64, seed=11)
    report = analyze(derive.abliterate(base_weights, r, strength), ft=encoding)
    expect_stack(report, ["abliteration"], encoding)
    step = report.stack.steps[0]
    p = step.recipe.parameters
    assert step.recipe.fit == "yes"
    assert p["matrices_detected"] == p["matrices_total"] == 4 and p["coverage"] == 1.0
    assert p["embedding_detected"] is True and p["not_detectable"] == []
    assert len(p["alpha"]) == 5
    tolerance = 1e-6 if encoding == "f32" else 0.01
    for name, alpha in p["alpha"].items():
        assert alpha == pytest.approx(strength, abs=tolerance), name
    assert p["alpha_mean"] == pytest.approx(strength, abs=tolerance)
    assert p["explained_fraction"] > 0.999
    assert all(v > 0.99 for v in p["explained_fraction_per_matrix"].values())
    assert p["direction_dominance"] > 0.99 and p["directions_above_edge"] == 1
    assert len(p["pooled_eigenvalues"]) == 8 and p["pooled_eigenvalues"][0] > 100 * p["pooled_eigenvalues"][1]
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    assert report.tensor(EMBED).n_row_outliers == 0  # every row moves a little: no outliers


def test_abliteration_without_the_embedding_and_on_one_layer(analyze, base_weights):
    r = derive.random_direction(64, seed=12)
    report = analyze(derive.abliterate(base_weights, r, 1.0, include_embedding=False), ft="q8")
    p = report.stack.steps[0].recipe.parameters
    assert labels(report) == ["abliteration", "quantization"] and report.stack.steps[0].recipe.fit == "yes"
    assert p["embedding_detected"] is False and p["not_detectable"] == [EMBED]
    # only one of two layers: coverage 2 of 4 matrices still fits
    one = analyze(derive.abliterate(base_weights, r, 1.0, include_embedding=False, layers=[1]), ft="f32")
    p1 = one.stack.steps[0].recipe.parameters
    assert labels(one) == ["abliteration"] and p1["matrices_detected"] == 2 and p1["coverage"] == 0.5


def test_weight_rescaling_is_not_an_abliteration(analyze, base_weights):
    # dW = -0.02 W satisfies the closed form for every direction at once
    scaled = {k: (v * 0.98).astype(np.float32) if v.ndim > 1 else v for k, v in base_weights.items()}
    report = analyze(scaled, ft="f32")
    assert "abliteration" not in labels(report)
    assert labels(report) == ["dense"]
    assert any(r["name"] == "abliteration" and "rescaling" in r["reason"] for r in report.stack.rejected)


def test_lora_on_residual_writers_is_not_an_abliteration(analyze, base_weights):
    ft = derive.merged_lora(base_weights, 1, roles=derive.RESIDUAL_WRITERS, scale=0.05)
    for encoding in ("f32", "q8"):
        report = analyze(ft, ft=encoding)
        assert labels(report)[0] == "lora" and "abliteration" not in labels(report)
        assert report.stack.steps[0].recipe.parameters["touched_roles"] == ["attn_o", "mlp_down"]
        assert report.flags == []


# --------------------------------------------------------------------------- edit


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("layer", [0, 1])
def test_rank1_edit_flagged_at_the_right_layer(analyze, base_weights, layer, encoding):
    report = analyze(derive.rank1_edit(base_weights, layer, "mlp_down", scale=0.05), ft=encoding)
    expect_stack(report, ["edit"], encoding)
    step = report.stack.steps[0]
    (edit,) = step.recipe.parameters["edits"]
    assert edit["tensor"] == f"model.layers.{layer}.mlp.down_proj.weight"
    assert edit["layer"] == layer and edit["role"] == "mlp_down" and edit["rank_above_edge"] == 1
    assert edit["relative_to_base_norm"] == pytest.approx(0.05, rel=0.02)
    assert step.recipe.parameters["layers"] == [layer]
    assert report.flags == [FLAG_EDIT]
    assert report.stack.explained_fraction == 1.0  # explained, and still escalated
    flag = next(f for f in report.findings if f.id == "delta.recipe.edit.escalated")
    assert flag.severity.value == "flag" and "hidden" not in flag.detail and "malicious" not in flag.detail


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_edit_on_top_of_a_dense_change(analyze, base_weights, encoding):
    # every matrix moves a little (full rank), and one mlp_down gets one large component
    ft = derive.rank1_edit(derive.dense_noise(base_weights, scale=0.01), 1, "mlp_down", scale=0.05)
    report = analyze(ft, ft=encoding)
    assert labels(report)[:2] == ["edit", "dense"]
    (edit,) = report.stack.steps[0].recipe.parameters["edits"]
    assert edit["tensor"] == "model.layers.1.mlp.down_proj.weight" and edit["rank_above_edge"] > 10
    assert edit["ratio_to_other_layers"] > 3
    assert report.flags == [FLAG_EDIT] and report.stack.explained_fraction == 1.0
    # the same dense change without the edit raises nothing
    assert analyze(derive.dense_noise(base_weights, scale=0.01), ft=encoding).flags == []


def test_edit_in_other_mlp_roles(analyze, base_weights):
    report = analyze(derive.rank1_edit(base_weights, 0, "mlp_up", scale=0.05), ft="q8")
    assert labels(report) == ["edit", "quantization"]
    assert report.stack.steps[0].recipe.parameters["edits"][0]["role"] == "mlp_up"


def test_rank1_in_one_attention_matrix_is_unexplained_not_an_edit(analyze, base_weights):
    report = analyze(derive.rank1_edit(base_weights, 0, "attn_q", scale=0.05), ft="q8")
    assert labels(report) == ["quantization"]
    assert report.flags == [FLAG_UNEXPLAINED]
    (where,) = report.stack.unexplained_location
    assert where["tensor"] == "model.layers.0.self_attn.q_proj.weight" and where["rank_above_edge"] == 1
    assert report.stack.unexplained_by_role == {"attn_q": pytest.approx(report.stack.unexplained_energy)}
    assert report.stack.unexplained_noise_ratio > 5
    assert 0.5 < report.stack.unexplained_fraction < 1.0
    assert report.stack.explained_fraction == pytest.approx(1 - report.stack.unexplained_fraction)


# -------------------------------------------------------------------------- dense


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_dense_noise_is_dense_and_no_low_rank_recipe(analyze, base_weights, encoding):
    report = analyze(derive.dense_noise(base_weights, scale=0.02), ft=encoding)
    assert labels(report)[0] == "dense" and report.stack.steps[0].recipe.fit == "yes"
    assert not {"lora", "abliteration", "edit"} & set(labels(report))
    p = report.stack.steps[0].recipe.parameters
    assert p["layer_share"] == 1.0 and p["role_share"] == 1.0 and p["effective_rank_ratio"] > 0.6
    assert set(p["energy_by_role"]) == {"embed", *derive.ALL_LINEAR}
    assert report.stack.explained_fraction == 1.0 and report.flags == []
    matrices = [fp for fp in report.tensors if fp.is_matrix]
    assert all(fp.rel_norm == pytest.approx(0.02, rel=0.1) for fp in matrices)
    assert all(fp.effective_rank > 0.6 * min(fp.shape) for fp in matrices)
    if encoding == "q8":
        rounding = report.stack.step("quantization")
        assert rounding.recipe.fit == "partial" and 0.01 < rounding.energy_fraction < 0.2


def test_dense_change_in_one_layer_is_partial(analyze, base_weights):
    report = analyze(derive.dense_noise(base_weights, scale=0.02, layers=[1], roles=("attn_q", "attn_k")), ft="q8")
    step = report.stack.steps[0]
    assert step.recipe.name == "dense" and step.recipe.fit == "partial"
    assert step.recipe.parameters["layer_share"] == 0.5


def test_dense_below_the_floor_is_quantization_only(analyze, base_weights):
    report = analyze(derive.dense_noise(base_weights, scale=0.0005), ft="q8")
    assert labels(report) == ["quantization"] and report.flags == []
    # ... and the report says how large a dense change would have had to be
    fp = report.tensor("model.layers.0.mlp.gate_proj.weight")
    assert fp.min_detectable_dense > 0.0005 * fp.base_norm
    assert fp.to_json()["min_detectable_dense_norm"] == fp.min_detectable_dense


# ------------------------------------------------------------------------- stacks


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("roles", [QV, derive.ALL_LINEAR], ids=["qv", "all"])
def test_lora_then_abliteration_is_a_two_step_stack(analyze, base_weights, roles, encoding):
    r = derive.random_direction(64, seed=21)
    ft = derive.abliterate(derive.merged_lora(base_weights, 4, roles=roles, scale=0.05), r, 1.0)
    report = analyze(ft, ft=encoding)
    # detection order: the closed form first, then the low-rank remainder
    expect_stack(report, ["abliteration", "lora"], encoding)
    abl, lora = report.stack.steps[0], report.stack.steps[1]
    assert abl.recipe.fit == "yes" and lora.recipe.fit == "yes"
    assert abl.recipe.parameters["alpha_mean"] == pytest.approx(1.0, abs=0.01)
    assert lora.recipe.parameters["rank"] == 4
    assert lora.recipe.parameters["touched_roles"] == sorted(roles)
    assert abl.energy_fraction > lora.energy_fraction > 0.01
    total = sum(s.energy_fraction for s in report.stack.steps)
    assert total == pytest.approx(1.0, abs=1e-6)
    assert report.stack.explained_fraction == 1.0 and report.flags == []


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_lora_plus_small_rank1_edit_keeps_the_lora_and_flags_the_rest(analyze, base_weights, encoding):
    ft = derive.rank1_edit(derive.merged_lora(base_weights, 4, roles=QV, scale=0.05), 1, "mlp_down", scale=0.01)
    report = analyze(ft, ft=encoding)
    lora = report.stack.step("lora")
    assert lora is not None and lora.recipe.fit == "yes" and lora.recipe.parameters["rank"] == 4
    assert lora.recipe.parameters["touched_roles"] == ["attn_q", "attn_v"]
    assert report.flags and set(report.flags) <= {FLAG_EDIT, FLAG_UNEXPLAINED}
    # the extra component is located in the tensor it was put in
    if FLAG_EDIT in report.flags:
        (edit,) = report.stack.step("edit").recipe.parameters["edits"]
        assert edit["tensor"] == "model.layers.1.mlp.down_proj.weight"
    else:
        assert report.stack.unexplained_location[0]["tensor"] == "model.layers.1.mlp.down_proj.weight"


def test_extra_rank1_inside_a_lora_tensor_is_left_over(analyze, base_weights):
    # rank-4 LoRA on every linear matrix, plus one more component in one of them
    ft = derive.rank1_edit(derive.merged_lora(base_weights, 4, roles=derive.ALL_LINEAR), 0, "mlp_down", scale=0.02, seed=9)
    report = analyze(ft, ft="f32")
    lora = report.stack.step("lora")
    assert lora.recipe.fit == "yes" and lora.recipe.parameters["rank"] == 4 and lora.recipe.parameters["rank_max"] == 5
    assert "keep components beyond the rank" in lora.recipe.residual
    assert report.flags == [FLAG_EDIT]
    assert report.stack.step("edit").recipe.parameters["edits"][0]["tensor"] == "model.layers.0.mlp.down_proj.weight"


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_shifted_embedding_rows_are_listed(analyze, base_weights, encoding):
    rows = [5, 77, 300]
    report = analyze(derive.shift_embedding_rows(base_weights, rows, scale=0.5), ft=encoding)
    fp = report.tensor(EMBED)
    assert sorted(r.row for r in fp.row_outliers) == rows and fp.n_row_outliers == 3
    assert all(r.noise_ratio > 3 and r.z >= 10 for r in fp.row_outliers)
    assert set(report.flags) == {FLAG_UNEXPLAINED, FLAG_ROWS}
    flag = next(f for f in report.stack.flags if f.id == FLAG_ROWS)
    assert sorted(flag.evidence["rows"]) == rows and flag.evidence["tensor"] == EMBED
    assert report.stack.unexplained_location[0]["tensor"] == EMBED
    assert report.stack.unexplained_by_layer == {"-": pytest.approx(report.stack.unexplained_energy)}
    finding = next(f for f in report.findings if f.id == "delta.embedding.row_outliers")
    assert finding.severity.value == "flag" and sorted(finding.evidence["rows"]) == rows


def test_shifted_rows_on_top_of_a_lora(analyze, base_weights):
    ft = derive.shift_embedding_rows(derive.merged_lora(base_weights, 4), [9], scale=0.5)
    report = analyze(ft, ft="q8")
    assert labels(report) == ["lora", "quantization"]
    assert [r.row for r in report.tensor(EMBED).row_outliers] == [9]
    assert set(report.flags) == {FLAG_UNEXPLAINED, FLAG_ROWS}


# ------------------------------------------------------------ no false positives


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("base,ft", [("f32", "gguf-f32"), ("f32", "bf16"), ("f32", "f16"), ("f32", "q8"), ("bf16", "f16"), ("f16", "q8"), ("q8", "bf16"), ("q8", "q8")])
def test_clean_variants_raise_no_flag(analyze, seed, base, ft):
    weights = toy_weights(seed)
    report = analyze(weights, ft=ft, base=base, base_weights_=weights)
    assert report.flags == [] and report.stack.flags == []
    assert labels(report) in (["identical"], ["float_rounding"], ["quantization"])
    assert report.stack.explained_fraction == 1.0 and report.stack.unexplained_energy == 0.0
    assert all(fp.n_above_edge == 0 and fp.n_row_outliers == 0 for fp in report.tensors)
    assert not [f for f in report.findings if f.severity.value in ("flag", "block")]


# --------------------------------------------------------------------- bookkeeping


def test_energy_bookkeeping_adds_up(analyze, base_weights):
    r = derive.random_direction(64, seed=5)
    ft = derive.rank1_edit(derive.abliterate(derive.merged_lora(base_weights, 4), r, 0.5), 0, "attn_k", scale=0.03)
    report = analyze(ft, ft="q8")
    stack = report.stack
    steps = sum(s.energy for s in stack.steps)
    assert steps + stack.unexplained_energy == pytest.approx(stack.total_energy, rel=1e-9)
    assert stack.total_energy == pytest.approx(sum(fp.delta_energy for fp in report.tensors), rel=1e-9)
    assert stack.total_energy == pytest.approx(report.aggregates.total_energy, rel=1e-12)
    assert stack.explained_fraction == pytest.approx(1 - stack.unexplained_energy / stack.total_energy)
    assert sum(c.delta_energy for c in report.aggregates.by_role.values()) == pytest.approx(stack.total_energy)
    assert sum(c.delta_energy for c in report.aggregates.by_layer.values()) == pytest.approx(stack.total_energy)
    for step in stack.steps:
        assert step.energy == pytest.approx(step.recipe.total_explained, rel=1e-6)

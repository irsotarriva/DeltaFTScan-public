"""Linear-family merges: coefficients are recovered, clean cases raise no flag."""

from __future__ import annotations

import json

import numpy as np
import pytest
from merge_helpers import flag_ids, parent, run_check

from deltaftscan.delta import merge_constants as C
from deltaftscan.io import quant
from tests.toy import merges as M

#: recovery tolerance on coefficients: float files, and files with Q8_0 noise
TOL_FLOAT = 1e-5
TOL_Q8 = 3e-3


def _pick(parents, names):
    return {n: parents[n] for n in names}


@pytest.mark.parametrize(("dtype", "tol"), [("F32", TOL_FLOAT), ("Q8_0", TOL_Q8)])
def test_linear_60_40(tmp_path, base, parents, dtype, tol):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AB"), base,
        merged_dtype=dtype, parent_dtype=dtype, declared={"A": 0.6, "B": 0.4}, method="linear",
    )  # fmt: skip
    assert rep.method["best_match"] == "linear" and rep.method["result"] == "consistent"
    for name, want in (("A", 0.6), ("B", 0.4)):
        p = parent(rep, name)
        assert p.status == "confirmed" and p.proportion == "within tolerance"
        assert abs(p.alpha - want) < tol
        assert abs(p.alpha - want) < 5 * p.stderr + 1e-7  # the uncertainty is honest
    assert flag_ids(rep) == []
    tv = rep.fit["task_vector"]
    assert tv["identifiable"] and tv["at_noise"] and abs(tv["sum"] - 1.0) < 2 * tol
    assert rep.residual["above_noise"] is False
    assert rep.structure["tensors_fitted"] == 24 and rep.structure["tensors_skipped"] == 0
    assert all(f.confidence.value == "weight-level only" and f.id.startswith("merge.") for f in rep.findings)
    json.dumps(rep.to_json())  # serialisable


def test_q8_noise_is_reported_with_a_limit(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, merged_dtype="Q8_0", parent_dtype="Q8_0")
    r = rep.residual
    assert 0.002 < r["noise_fraction"] < 0.03
    assert 0.02 < r["detection_limit_weight"] < 0.1
    assert "quantized" in rep.notes[0]
    # the global fit residual sits at the predicted noise, not below or far above it
    tv = rep.fit["task_vector"]
    assert 0.9 < tv["residual_energy"] / tv["noise_energy"] < 1.1


def test_float_merged_from_quantized_parents(tmp_path, base, parents):
    """Only the parents and the base are Q8_0; the merged file is float."""
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, parent_dtype="Q8_0")
    assert rep.method["best_match"] == "linear" and flag_ids(rep) == []
    assert abs(parent(rep, "A").alpha - 0.6) < TOL_Q8 and abs(parent(rep, "B").alpha - 0.4) < TOL_Q8


def test_three_way(tmp_path, base, parents):
    merged = M.merge_linear([parents[n] for n in "ABC"], [0.5, 0.3, 0.2])
    rep = run_check(tmp_path, merged, _pick(parents, "ABC"), base, declared={"A": 0.5, "B": 0.3, "C": 0.2})
    assert rep.method["best_match"] == "linear" and flag_ids(rep) == []
    assert [round(p.alpha, 5) for p in rep.parents] == [0.5, 0.3, 0.2]
    assert all(p.proportion == "within tolerance" for p in rep.parents)


@pytest.mark.parametrize(("dtype", "tol"), [("F32", TOL_FLOAT), ("Q8_0", TOL_Q8)])
def test_task_arithmetic_weights_not_summing_to_one(tmp_path, base, parents, dtype, tol):
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"]], [0.8, 0.7])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AB"), base,
        merged_dtype=dtype, parent_dtype=dtype, declared={"A": 0.8, "B": 0.7}, method="task_arithmetic",
    )  # fmt: skip
    assert rep.method["best_match"] == "task_arithmetic" and rep.method["result"] == "consistent"
    assert abs(parent(rep, "A").alpha - 0.8) < tol and abs(parent(rep, "B").alpha - 0.7) < tol
    assert abs(rep.fit["task_vector"]["sum"] - 1.5) < 2 * tol
    assert flag_ids(rep) == []


def test_negative_task_vector(tmp_path, base, parents):
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"]], [1.0, -0.5])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base)
    p = parent(rep, "B")
    assert p.status == "confirmed" and abs(p.alpha + 0.5) < TOL_FLOAT and p.note == "negative coefficient"


def test_per_layer_gradient(tmp_path, base, parents):
    g = M.layer_gradient([0.2, 0.8], 2)
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"]], [g, lambda n: 1.0 - g(n)])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AB"), base, declared={"A": [0.2, 0.8], "B": [0.8, 0.2]}, method="linear"
    )
    assert rep.method["best_match"] == "linear_per_layer" and rep.method["result"] == "consistent"
    rows = rep.fit["per_layer"]
    assert [row["layer"] for row in rows] == [0, 1]
    np.testing.assert_allclose(rows[0]["coefficients"], [0.2, 0.8], atol=TOL_FLOAT)
    np.testing.assert_allclose(rows[1]["coefficients"], [0.8, 0.2], atol=TOL_FLOAT)
    assert rows[0]["unexplained_fraction_global_fit"] > 0.1 and rows[0]["unexplained_fraction_group_fit"] < 1e-9
    sig = rep.signatures["per_layer"]
    assert sig["consistent"] and sig["varies"] and sig["coefficient_range"][0] == pytest.approx(0.6, abs=1e-4)
    assert rep.signatures["linear"]["consistent"] is False
    assert all(p.proportion == "within tolerance" for p in rep.parents)
    assert flag_ids(rep) == []
    roles = {row["role"] for row in rep.fit["per_role"]}
    assert {"embed", "attn_q", "mlp_down", "norm"} <= roles


def test_per_layer_gradient_declared_wrong(tmp_path, base, parents):
    g = M.layer_gradient([0.2, 0.8], 2)
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"]], [g, lambda n: 1.0 - g(n)])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, declared={"A": [0.5, 0.5], "B": [0.8, 0.2]})
    assert parent(rep, "A").proportion == "off by up to 0.300 per layer"
    assert parent(rep, "B").proportion == "within tolerance"
    assert flag_ids(rep) == ["merge.proportion.off"]


def test_linear_without_normalisation_is_a_full_weight_combination(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.9, 0.4], normalize=False)
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, declared={"A": 0.9, "B": 0.4}, method="linear")
    assert rep.method["best_match"] == "linear_weights" and rep.method["result"] == "consistent"
    assert abs(rep.fit["full_weights"]["sum"] - 1.3) < TOL_FLOAT
    assert parent(rep, "A").fitted_basis == "full-weight fit"
    assert abs(parent(rep, "A").fitted_weight - 0.9) < TOL_FLOAT
    assert all(p.proportion == "within tolerance" for p in rep.parents) and flag_ids(rep) == []


def test_without_base_only_full_weights_are_fitted(tmp_path, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), None, declared={"A": 0.6, "B": 0.4}, method="linear")
    assert rep.base is None and rep.fit["task_vector"] is None
    assert rep.method["best_match"] == "linear" and "no base given" in rep.method["reading"]
    assert abs(parent(rep, "A").fitted_weight - 0.6) < TOL_FLOAT
    assert abs(rep.fit["full_weights"]["sum"] - 1.0) < TOL_FLOAT
    assert flag_ids(rep) == [] and any("No base given" in n for n in rep.notes)


def test_bf16_safetensors(tmp_path, base, parents):
    """All files bf16 safetensors; the merge is made from the bf16 parents, as a merge
    tool reading those files would."""

    def bf16(weights):
        return {k: quant.dequantize(quant.quantize(v, "BF16"), "BF16").reshape(v.shape) for k, v in weights.items()}

    b, pa, pb = bf16(base), bf16(parents["A"]), bf16(parents["B"])
    merged = M.merge_task_arithmetic(b, [pa, pb], [0.6, 0.4])
    rep = run_check(
        tmp_path, merged, {"A": pa, "B": pb}, b,
        merged_dtype="BF16", parent_dtype="BF16", fmt="safetensors", declared={"A": 0.6, "B": 0.4},
    )  # fmt: skip
    assert rep.method["best_match"] == "linear" and flag_ids(rep) == []
    assert abs(parent(rep, "A").alpha - 0.6) < 2e-3 and abs(parent(rep, "B").alpha - 0.4) < 2e-3
    assert rep.structure["quantized_sources"] is False
    tv = rep.fit["task_vector"]
    assert tv["residual_energy"] < C.NOISE_FACTOR * tv["noise_energy"]


def test_row_chunks_give_the_same_fit(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    whole = run_check(tmp_path / "w", merged, _pick(parents, "AB"), base)
    chunked = run_check(tmp_path / "c", merged, _pick(parents, "AB"), base, chunk_elements=5000)
    for name in "AB":
        assert parent(chunked, name).alpha == pytest.approx(parent(whole, name).alpha, abs=1e-12)
    assert chunked.fit["task_vector"]["elements"] == whole.fit["task_vector"]["elements"] == 131456
    assert chunked.method["best_match"] == "linear" and flag_ids(chunked) == []


def test_two_runs_give_identical_json(tmp_path, base, parents):
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"], parents["U"]], [0.6, 0.4, 0.1])
    first = run_check(tmp_path, merged, _pick(parents, "AB"), base, merged_dtype="Q8_0", parent_dtype="Q8_0")
    second = run_check(tmp_path, merged, _pick(parents, "AB"), base, merged_dtype="Q8_0", parent_dtype="Q8_0")
    a = json.dumps(first.to_json(), sort_keys=True)
    assert a == json.dumps(second.to_json(), sort_keys=True)
    assert "NaN" not in a and "Infinity" not in a

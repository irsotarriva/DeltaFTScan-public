"""Method signatures: SLERP, TIES, DARE and passthrough are told apart and their
parameters (t, density, weights, layer map) are recovered."""

from __future__ import annotations

import pytest
from merge_helpers import flag_ids, parent, run_check

from tests.toy import merges as M


def _pick(parents, names):
    return {n: parents[n] for n in names}


# ----------------------------------------------------------------------------- SLERP


@pytest.mark.parametrize("with_base", [True, False])
def test_slerp_t_recovered(tmp_path, base, parents, with_base):
    merged = M.merge_slerp(parents["A"], parents["C"], 0.3)
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base if with_base else None, method="slerp", declared_t=0.3)
    assert rep.method["best_match"] == "slerp" and rep.method["result"] == "consistent"
    s = rep.signatures["slerp"]
    assert s["consistent"] and s["t"] == pytest.approx(0.3, abs=1e-4)
    assert s["score"] == pytest.approx(1.0, abs=0.01) and s["tensors_resolved"] >= 10
    assert all(row["t"] == pytest.approx(0.3, abs=1e-3) for row in s["t_per_layer"])
    assert rep.method["t_result"] == "within tolerance" and rep.method["t_counted_from"] == "A"
    # the norm vectors of the two parents are nearly parallel: linearly interpolated, as mergekit does
    assert parent(rep, "A").status == "confirmed" and parent(rep, "C").status == "confirmed"
    assert parent(rep, "A").fitted_weight == pytest.approx(0.7, abs=2e-3)
    assert flag_ids(rep) == []


def test_slerp_t_counted_from_the_other_parent(tmp_path, base, parents):
    merged = M.merge_slerp(parents["A"], parents["C"], 0.3)
    rep = run_check(tmp_path, merged, _pick(parents, "CA"), base, method="slerp", declared_t=0.3)
    assert rep.signatures["slerp"]["t"] == pytest.approx(0.7, abs=1e-4)
    assert rep.method["t_result"] == "within tolerance" and rep.method["t_counted_from"] == "A"
    wrong = run_check(tmp_path / "w", merged, _pick(parents, "AC"), base, method="slerp", declared_t=0.5)
    assert wrong.method["t_result"] == "off by -0.200" and flag_ids(wrong) == ["merge.slerp.t.off"]


def test_slerp_per_layer_t(tmp_path, base, parents):
    t = M.layer_gradient([0.2, 0.8], 2)
    merged = M.merge_slerp(parents["A"], parents["C"], t)
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="slerp")
    assert rep.method["best_match"] == "slerp"
    rows = {row["layer"]: row["t"] for row in rep.signatures["slerp"]["t_per_layer"]}
    assert rows[0] == pytest.approx(0.2, abs=1e-3) and rows[1] == pytest.approx(0.8, abs=1e-3)


def test_slerp_and_linear_interpolation_are_told_apart(tmp_path, base, parents):
    linear = M.merge_linear([parents["A"], parents["C"]], [0.7, 0.3])
    rep = run_check(tmp_path, linear, _pick(parents, "AC"), base, method="slerp")
    assert rep.method["best_match"] == "linear" and rep.method["result"] == "differs"
    assert abs(rep.signatures["slerp"]["score"]) < 0.05
    assert flag_ids(rep) == ["merge.method.differs"]


def test_slerp_seen_through_q8_noise(tmp_path, base, parents):
    merged = M.merge_slerp(parents["A"], parents["C"], 0.3)
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base, method="slerp", merged_dtype="Q8_0", parent_dtype="Q8_0"
    )
    assert rep.method["best_match"] == "slerp" and flag_ids(rep) == []
    assert rep.signatures["slerp"]["t"] == pytest.approx(0.3, abs=5e-3)
    assert rep.signatures["slerp"]["score"] == pytest.approx(1.0, abs=0.1)


# ------------------------------------------------------------------------------ TIES


def test_ties_density_and_weights(tmp_path, base, parents):
    merged = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.5])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="ties", declared={"A": 0.7, "C": 0.4}, densities={"A": 0.5, "C": 0.5},
    )  # fmt: skip
    assert rep.method["best_match"] == "ties" and rep.method["result"] == "consistent"
    sig = rep.signatures["masked"]
    assert sig["box_fill"] == pytest.approx(1.0) and sig["mixed_sign_share"] == 0.0
    assert sig["zero_fraction"] == pytest.approx(0.25, abs=0.01)
    assert sig["elements_reproduced"] == pytest.approx(1.0) and sig["elected_sign_agreement"] > 0.999
    assert sig["slope_curve"][0]["kept_fraction"] == pytest.approx(0.5, abs=0.03)  # the trim step, by magnitude rank
    for name, weight in (("A", 0.7), ("C", 0.4)):
        p = parent(rep, name)
        assert p.status == "confirmed"
        assert p.fitted_density == pytest.approx(0.5, abs=0.005) and p.density == "within tolerance"
        assert p.fitted_weight == pytest.approx(weight, abs=1e-5) and p.proportion == "within tolerance"
        assert p.fitted_basis == "single-parent elements"
    # the plain linear coefficient is not the declared weight for a masked merge
    assert abs(parent(rep, "C").alpha - 0.4) > 0.03
    assert rep.residual["unexplained_fraction"] == pytest.approx(0.0, abs=1e-6)
    assert flag_ids(rep) == []


def test_ties_three_parents_with_different_densities(tmp_path, base, parents):
    merged = M.merge_ties(base, [parents[n] for n in "ABC"], [0.7, 0.4, 0.5], [0.5, 0.3, 0.8])
    rep = run_check(
        tmp_path, merged, _pick(parents, "ABC"), base,
        method="ties", declared={"A": 0.7, "B": 0.4, "C": 0.5}, densities={"A": 0.5, "B": 0.3, "C": 0.8},
    )  # fmt: skip
    assert rep.method["best_match"] == "ties" and flag_ids(rep) == []
    assert [round(p.fitted_density, 2) for p in rep.parents] == [0.5, 0.3, 0.8]
    assert [round(p.fitted_weight, 4) for p in rep.parents] == [0.7, 0.4, 0.5]


def test_ties_with_normalised_weights(tmp_path, base, parents):
    """mergekit ``normalize: true``: only relative weights are left in the file."""
    merged = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.3], normalize=True)
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="ties", declared={"A": 0.7, "C": 0.4}, densities={"A": 0.5, "C": 0.3},
    )  # fmt: skip
    assert rep.method["best_match"] == "ties" and flag_ids(rep) == []
    assert rep.signatures["masked"]["weights_normalised"] is True
    assert parent(rep, "A").fitted_weight == pytest.approx(0.7 / 1.1, abs=1e-4)
    assert parent(rep, "C").fitted_density == pytest.approx(0.3, abs=0.005)
    assert all(p.proportion == "within tolerance" and "normalised" in p.note for p in rep.parents)


def test_ties_wrong_density_and_weight_declared(tmp_path, base, parents):
    merged = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.5])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="ties", declared={"A": 0.7, "C": 0.9}, densities={"A": 0.5, "C": 0.9},
    )  # fmt: skip
    assert parent(rep, "C").density == "off by -0.400" and parent(rep, "C").proportion == "off by -0.500"
    assert parent(rep, "A").density == "within tolerance" and parent(rep, "A").proportion == "within tolerance"
    assert flag_ids(rep) == ["merge.density.off", "merge.proportion.off"]


def test_ties_declared_but_weights_are_linear(tmp_path, base, parents):
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["C"]], [0.7, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="ties", densities={"A": 0.5, "C": 0.5})
    assert rep.method["best_match"] == "task_arithmetic" and rep.method["result"] == "differs"
    assert "merge.method.differs" in flag_ids(rep)
    assert parent(rep, "A").density == "not testable"


def test_ties_single_parent_density_one_is_linear(tmp_path, base, parents):
    # one parent at density 1: TIES drops nothing, so it is the parent itself
    merged = M.merge_task_arithmetic(base, [parents["A"]], [1.0])
    rep = run_check(tmp_path, merged, _pick(parents, "A"), base, method="ties", declared={"A": 1}, densities={"A": 1})
    assert rep.method["result"] == "consistent"
    assert "merge.method.differs" not in flag_ids(rep)


def test_ties_two_parents_density_one_still_differs_from_linear(tmp_path, base, parents):
    # sign election still acts with two parents, so a linear result is a mismatch
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["C"]], [0.7, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="ties", densities={"A": 1, "C": 1})
    assert rep.method["result"] == "differs"


def test_ties_trim_step_seen_through_q8_noise(tmp_path, base, parents):
    merged = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.5])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="ties", densities={"A": 0.5, "C": 0.5}, merged_dtype="Q8_0", parent_dtype="Q8_0",
    )  # fmt: skip
    assert rep.method["best_match"] == "ties" and rep.method["result"] == "consistent"
    sig = rep.signatures["masked"]
    assert sig["elements_exact"] == 0 and "not available" in sig["exact_patterns"]
    for p in rep.parents:
        assert p.fitted_density == pytest.approx(0.5, abs=0.05) and p.density == "within tolerance"
        assert p.fitted_weight is None  # weights are not estimated from noisy files
    assert rep.residual["unexplained_fraction"] is None
    assert flag_ids(rep) == []


# ------------------------------------------------------------------------------ DARE


@pytest.mark.parametrize(("sign_consensus", "method"), [(False, "dare_linear"), (True, "dare_ties")])
def test_dare_density_and_variant(tmp_path, base, parents, sign_consensus, method):
    merged = M.merge_dare(
        base, [parents["A"], parents["C"]], [0.6, 0.5], [0.5, 0.5], seed=5, sign_consensus=sign_consensus
    )
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method=method, declared={"A": 0.6, "C": 0.5}, densities={"A": 0.5, "C": 0.5},
    )  # fmt: skip
    assert rep.method["best_match"] == method and rep.method["result"] == "consistent"
    sig = rep.signatures["masked"]
    assert sig["box_fill"] == pytest.approx(0.25, abs=0.02)  # zeros do not depend on magnitude
    assert sig["single_parent_ratio"] == pytest.approx([1.2, 1.0], abs=1e-5)  # weight / density
    if sign_consensus:
        assert sig["mixed_sign_share"] == 0.0
    else:
        assert sig["mixed_sign_share"] == pytest.approx(0.5, abs=0.03)
    for name, weight in (("A", 0.6), ("C", 0.5)):
        p = parent(rep, name)
        assert p.fitted_density == pytest.approx(0.5, abs=0.01) and p.density == "within tolerance"
        assert p.fitted_weight == pytest.approx(weight, abs=0.01) and p.proportion == "within tolerance"
    assert flag_ids(rep) == []


def test_dare_unequal_densities(tmp_path, base, parents):
    merged = M.merge_dare(base, [parents["A"], parents["C"]], [0.6, 0.5], [0.7, 0.3], seed=5)
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="ties", densities={"A": 0.7, "C": 0.5})
    assert rep.method["best_match"] == "dare_linear" and rep.method["result"] == "differs"
    assert parent(rep, "A").fitted_density == pytest.approx(0.7, abs=0.01)
    assert parent(rep, "C").fitted_density == pytest.approx(0.3, abs=0.01)
    assert parent(rep, "C").density.startswith("off by -0.19")
    assert flag_ids(rep) == ["merge.density.off", "merge.method.differs"]


def test_dare_ties_with_normalised_weights(tmp_path, base, parents):
    merged = M.merge_dare(
        base, [parents["A"], parents["C"]], [0.6, 0.5], [0.7, 0.3], seed=5, sign_consensus=True, normalize=True
    )
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="dare_ties", declared={"A": 0.6, "C": 0.5}, densities={"A": 0.7, "C": 0.3},
    )  # fmt: skip
    assert rep.method["best_match"] == "dare_ties" and flag_ids(rep) == []
    assert parent(rep, "A").fitted_weight == pytest.approx(0.6 / 1.1, abs=1e-3)
    assert [p.density for p in rep.parents] == ["within tolerance"] * 2


def test_dare_hint_through_q8_noise(tmp_path, base, parents):
    merged = M.merge_dare(base, [parents["A"], parents["C"]], [0.6, 0.5], [0.5, 0.5], seed=5)
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="dare_linear", densities={"A": 0.5, "C": 0.5}, merged_dtype="Q8_0", parent_dtype="Q8_0",
    )  # fmt: skip
    assert rep.method["best_match"] == "dare" and rep.method["result"] == "consistent"
    sig = rep.signatures["masked"]
    assert sig["residual_scaling_correlation"] > 0.5 and "one common density" in sig["density_assumption"]
    assert parent(rep, "A").fitted_density == pytest.approx(0.5, abs=0.03)
    assert flag_ids(rep) == []


# ----------------------------------------------------------------------- passthrough


def _map(rep):
    return [(r["layer"], r["source"], r["source_layer"], r["status"]) for r in rep.signatures["passthrough"]["layers"]]


def test_passthrough_stack_with_shifted_layers(tmp_path, base, parents):
    """Three blocks from two-block parents: A0, A1, C1."""
    merged = M.merge_passthrough([(parents["A"], 0, 2), (parents["C"], 1, 2)])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="passthrough", declared_slices=[("A", 0, 2), ("C", 1, 2)],
    )  # fmt: skip
    assert rep.method["best_match"] == "passthrough" and rep.method["result"] == "consistent"
    assert _map(rep) == [(0, "A", 0, "exact"), (1, "A", 1, "exact"), (2, "C", 1, "exact")]
    assert rep.method["slices_result"] == "matches the declared slices"
    assert rep.structure["layer_counts_differ"] and rep.structure["layers"] == {"merged": 3, "A": 2, "C": 2, "base": 2}
    # the third block has no counterpart by name: said, and still mapped
    assert rep.structure["tensors_skipped"] == 11
    assert {f.id for f in rep.findings} >= {"merge.structure.layer_count", "merge.tensors.skipped", "merge.slices.match"}
    assert parent(rep, "A").status == "confirmed" and "2 block(s)" in parent(rep, "A").note
    assert parent(rep, "C").status == "confirmed" and parent(rep, "C").fitted_weight is None
    other = {r["tensor"]: r["source"] for r in rep.signatures["passthrough"]["other_tensors"]}
    assert other == {"model.embed_tokens.weight": "A", "model.norm.weight": "A"}
    assert flag_ids(rep) == []


def test_passthrough_same_layer_count(tmp_path, base, parents):
    merged = M.merge_passthrough([(parents["A"], 0, 1), (parents["C"], 1, 2)])
    rep = run_check(tmp_path, merged, _pick(parents, "ACU"), base, method="passthrough")
    assert rep.method["best_match"] == "passthrough"
    assert _map(rep) == [(0, "A", 0, "exact"), (1, "C", 1, "exact")]
    assert parent(rep, "U").status == "not found in the weights"
    assert flag_ids(rep) == ["merge.parent.not_found"]


def test_passthrough_declared_slices_differ(tmp_path, base, parents):
    merged = M.merge_passthrough([(parents["A"], 0, 2), (parents["C"], 1, 2)])
    rep = run_check(
        tmp_path, merged, _pick(parents, "AC"), base,
        method="passthrough", declared_slices=[("A", 0, 2), ("C", 0, 1)],
    )  # fmt: skip
    assert rep.method["slices_result"] == "differs from the declared slices"
    assert flag_ids(rep) == ["merge.slices.differ"]


def test_passthrough_requantized_copy_is_near_exact(tmp_path, base, parents):
    """Float parents, Q8_0 merged file: blocks match within quantization noise."""
    merged = M.merge_passthrough([(parents["A"], 0, 2), (parents["C"], 0, 2)])
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="passthrough", merged_dtype="Q8_0")
    assert rep.method["best_match"] == "passthrough"
    assert _map(rep) == [
        (0, "A", 0, "near-exact"),
        (1, "A", 1, "near-exact"),
        (2, "C", 0, "near-exact"),
        (3, "C", 1, "near-exact"),
    ]
    assert flag_ids(rep) == []


def test_row_chunks_do_not_change_the_method_results(tmp_path, base, parents):
    """Small chunks force every large matrix through the row-chunk path."""
    stack = M.merge_passthrough([(parents["A"], 0, 2), (parents["C"], 1, 2)])
    rep = run_check(tmp_path / "p", stack, _pick(parents, "AC"), base, chunk_elements=3000)
    assert _map(rep) == [(0, "A", 0, "exact"), (1, "A", 1, "exact"), (2, "C", 1, "exact")]
    ties = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.5])
    rep = run_check(tmp_path / "t", ties, _pick(parents, "AC"), base, method="ties", chunk_elements=3000)
    assert rep.method["best_match"] == "ties" and flag_ids(rep) == []
    # thresholds are read per chunk: the density estimate is slightly high, within tolerance
    assert parent(rep, "A").fitted_density == pytest.approx(0.5, abs=0.01)
    assert parent(rep, "C").fitted_weight == pytest.approx(0.4, abs=1e-5)


def test_passthrough_declared_but_weights_are_a_blend(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["C"]], [0.5, 0.5])
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base, method="passthrough")
    assert rep.method["best_match"] == "linear" and rep.method["result"] == "differs"
    assert all(r["status"] == "none" for r in rep.signatures["passthrough"]["layers"])

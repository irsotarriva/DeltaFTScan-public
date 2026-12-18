"""Declared parents and proportions against the fit: undeclared contributions, unused
parents, wrong proportions, parents that cannot be told apart."""

from __future__ import annotations

import numpy as np
import pytest
from merge_helpers import flag_ids, parent, run_check

from deltaftscan.delta import merge_constants as C
from deltaftscan.delta.merge import ParentSpec, check_merge
from deltaftscan.io import open_source
from tests.toy import merges as M
from tests.toy.models import write_toy_gguf


def _pick(parents, names):
    return {n: parents[n] for n in names}


def _with_undeclared(base, parents, weight):
    """0.6 A + 0.4 B declared, U mixed in on top."""
    return M.merge_task_arithmetic(base, [parents["A"], parents["B"], parents["U"]], [0.6, 0.4, weight])


@pytest.mark.parametrize("weight", [0.3, 0.1, 0.03])
def test_undeclared_parent_float(tmp_path, base, parents, weight):
    rep = run_check(tmp_path, _with_undeclared(base, parents, weight), _pick(parents, "AB"), base,
                    declared={"A": 0.6, "B": 0.4}, method="task_arithmetic")  # fmt: skip
    assert flag_ids(rep) == ["merge.residual.unexplained"]
    r = rep.residual
    assert r["above_noise"] and r["detection_limit_weight"] < 1e-3 < weight
    # the unexplained energy corresponds to the weight that was mixed in
    assert r["equivalent_weight"] == pytest.approx(weight, rel=0.1)
    assert r["unexplained_fraction"] == pytest.approx(weight**2 / (0.52 + weight**2), rel=0.2)
    # the declared parents are still found, with their proportions
    assert abs(parent(rep, "A").alpha - 0.6) < 2e-3 and abs(parent(rep, "B").alpha - 0.4) < 2e-3
    assert all(p.status == "confirmed" and p.proportion == "within tolerance" for p in rep.parents)
    assert rep.method["best_match"] == "unidentified" and rep.method["result"] == "not confirmed"
    # location and spectrum: a dense delta everywhere, most of it in the largest tensor
    assert r["top_tensors"][0]["tensor"] == "model.embed_tokens.weight"
    assert r["spectrum"]["median_stable_rank"] > C.LOW_STABLE_RANK
    assert {row["role"] for row in r["by_role"]} >= {"embed", "mlp_up"}
    flag = rep.flags[0]
    assert "undeclared parent" in flag.detail and flag.effect_size == pytest.approx(r["unexplained_fraction"], rel=1e-4)


@pytest.mark.parametrize(("weight", "seen"), [(0.3, True), (0.1, True), (0.03, False)])
def test_undeclared_parent_q8_down_to_the_stated_limit(tmp_path, base, parents, weight, seen):
    rep = run_check(tmp_path, _with_undeclared(base, parents, weight), _pick(parents, "AB"), base,
                    declared={"A": 0.6, "B": 0.4}, merged_dtype="Q8_0", parent_dtype="Q8_0")  # fmt: skip
    limit = rep.residual["detection_limit_weight"]
    assert 0.03 < limit < 0.1  # stated in the report; 0.03 is below it, 0.1 above
    assert rep.residual["above_noise"] is seen
    assert flag_ids(rep) == (["merge.residual.unexplained"] if seen else [])
    assert (weight > limit) is seen
    assert f"{limit:.2g}" in rep.residual["detection_limit"]
    if seen:
        assert rep.residual["equivalent_weight"] == pytest.approx(weight, rel=0.15)
    assert all(p.status == "confirmed" and p.proportion == "within tolerance" for p in rep.parents)


def test_undeclared_low_rank_contribution_has_low_stable_rank(tmp_path, base, parents):
    extra = M.low_rank_delta(base, seed=77, rank=2)
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["C"], extra], [0.6, 0.4, 0.3])
    rep = run_check(tmp_path, merged, _pick(parents, "AC"), base)
    assert flag_ids(rep) == ["merge.residual.unexplained"]
    spectrum = rep.residual["spectrum"]
    assert spectrum["median_stable_rank"] < 2.5 and "few directions" in spectrum["reading"]
    # four singular values hold it all, up to what the per-tensor fit of A and C absorbs
    assert rep.residual["top_tensors"][0]["spectrum"]["top_energy_fraction"] == pytest.approx(1.0, abs=1e-3)
    # only matrices carry it: the norm vectors have no share
    shares = {row["role"]: row["share_of_unexplained"] for row in rep.residual["by_role"]}
    assert shares["norm"] == 0.0


def test_candidate_file_that_is_not_declared_is_found(tmp_path, base, parents):
    rep = run_check(tmp_path, _with_undeclared(base, parents, 0.3), _pick(parents, "ABU"), base,
                    declared={"A": 0.6, "B": 0.4}, undeclared=("U",))  # fmt: skip
    u = parent(rep, "U")
    assert u.declared is False and u.status == "confirmed" and u.alpha == pytest.approx(0.3, abs=1e-5)
    assert flag_ids(rep) == ["merge.parent.undeclared"]
    assert rep.residual["above_noise"] is False and rep.method["best_match"] == "task_arithmetic"


def test_candidate_file_that_is_not_in_the_merge_raises_no_flag(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "ABU"), base, undeclared=("U",))
    assert parent(rep, "U").status == "not found in the weights" and flag_ids(rep) == []


@pytest.mark.parametrize("dtype", ["F32", "Q8_0"])
def test_declared_parent_that_was_not_used(tmp_path, base, parents, dtype):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.8, 0.2])
    rep = run_check(tmp_path, merged, _pick(parents, "ABC"), base, merged_dtype=dtype, parent_dtype=dtype)
    c = parent(rep, "C")
    assert c.status == "not found in the weights"
    assert abs(c.alpha) < 3 * c.stderr + 1e-7 and c.bound < C.PARENT_ABSENT_MAX
    assert parent(rep, "A").status == "confirmed" and parent(rep, "B").status == "confirmed"
    assert flag_ids(rep) == ["merge.parent.not_found"]
    f = rep.flags[0]
    assert "not found in the weights" in f.title and "consistent with zero" in f.detail
    assert f.evidence["bound"] == pytest.approx(c.bound, rel=1e-4)


def test_unused_parent_with_a_declared_weight_is_reported_once(tmp_path, base, parents):
    merged = M.merge_task_arithmetic(base, [parents["A"], parents["B"]], [0.8, 0.2])
    rep = run_check(tmp_path, merged, _pick(parents, "ABC"), base, declared={"A": 0.8, "B": 0.2, "C": 0.3})
    assert parent(rep, "C").status == "not found in the weights" and parent(rep, "C").proportion == "parent not found"
    # the two parents that are present match as declared, without renormalising 0.8 / 0.2 / 0.3
    assert parent(rep, "A").proportion == "within tolerance" and parent(rep, "A").note == ""
    assert parent(rep, "B").proportion == "within tolerance"
    assert flag_ids(rep) == ["merge.parent.not_found"]


def test_declared_parent_not_used_in_a_ties_merge(tmp_path, base, parents):
    merged = M.merge_ties(base, [parents["A"], parents["C"]], [0.7, 0.4], [0.5, 0.5])
    rep = run_check(tmp_path, merged, _pick(parents, "ACU"), base, method="ties")
    assert rep.method["best_match"] == "ties"
    assert parent(rep, "U").status == "not found in the weights"
    assert rep.signatures["masked"]["parents_with_pattern"] == ["A", "C"]
    assert flag_ids(rep) == ["merge.parent.not_found"]


def test_declared_proportions_wrong(tmp_path, base, parents):
    """The card says 0.5 / 0.5, the weights are 0.8 / 0.2."""
    merged = M.merge_linear([parents["A"], parents["B"]], [0.8, 0.2])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, declared={"A": 0.5, "B": 0.5}, method="linear")
    assert parent(rep, "A").proportion == "off by +0.300" and parent(rep, "B").proportion == "off by -0.300"
    assert parent(rep, "A").status == "confirmed" and parent(rep, "B").status == "confirmed"
    assert flag_ids(rep) == ["merge.proportion.off", "merge.proportion.off"]
    assert rep.method["result"] == "consistent"  # the method is right, the proportions are not
    assert "Declared 0.5, fitted 0.800" in rep.flags[0].detail


def test_declared_proportions_within_tolerance(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.63, 0.37])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, declared={"A": 0.6, "B": 0.4})
    assert parent(rep, "A").proportion_delta == pytest.approx(0.03, abs=1e-5)
    assert all(p.proportion == "within tolerance" for p in rep.parents) and flag_ids(rep) == []
    assert C.PROPORTION_TOL == 0.05


def test_declared_weights_that_a_linear_merge_normalises(tmp_path, base, parents):
    """mergekit linear divides by the sum: declared 3 and 1 are 0.75 and 0.25."""
    merged = M.merge_linear([parents["A"], parents["B"]], [3.0, 1.0])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, declared={"A": 3.0, "B": 1.0}, method="linear")
    assert all(p.proportion == "within tolerance" and "normalised" in p.note for p in rep.parents)
    assert flag_ids(rep) == []


def test_nearly_identical_parents_are_not_identifiable(tmp_path, base, parents):
    twin = {k: (v + 1e-4 * (parents["C"][k] - base[k])).astype(np.float32) for k, v in parents["A"].items()}
    merged = M.merge_linear([parents["A"], twin, parents["B"]], [0.3, 0.3, 0.4])
    rep = run_check(
        tmp_path, merged, {"A": parents["A"], "A2": twin, "B": parents["B"]}, base,
        declared={"A": 0.3, "A2": 0.3, "B": 0.4},
    )  # fmt: skip
    for name, other in (("A", "A2"), ("A2", "A")):
        p = parent(rep, name)
        assert p.status == "not identifiable" and p.alpha is None and p.fitted_weight is None
        assert p.proportion == "not testable"
        assert f"nearly collinear with {other}" in p.note and "combined coefficient of the group 0.600" in p.note
    b = parent(rep, "B")
    assert b.status == "confirmed" and b.alpha == pytest.approx(0.4, abs=1e-5) and b.proportion == "within tolerance"
    tv = rep.fit["task_vector"]
    assert tv["identifiable"] is False and tv["condition_number"] > C.COND_MAX
    values = {c["parent"]: c["value"] for c in tv["coefficients"]}
    assert values["A"] is None and values["A2"] is None and values["B"] == pytest.approx(0.4, abs=1e-5)
    assert {f.id for f in rep.findings if f.severity.value == "note"} == {"merge.parent.not_identifiable"}
    assert flag_ids(rep) == []  # the combination still explains the merge


def test_parent_identical_to_the_base(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, {"A": parents["A"], "B": parents["B"], "Z": base}, base)
    z = parent(rep, "Z")
    assert z.status == "not identifiable" and "identical to the base" in z.note
    assert parent(rep, "A").alpha == pytest.approx(0.6, abs=1e-5) and flag_ids(rep) == []


def test_only_one_of_two_parents_given(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "A"), base, declared={"A": 0.6}, missing_declared=["B"])
    assert parent(rep, "A").status == "confirmed" and parent(rep, "A").proportion == "within tolerance"
    assert flag_ids(rep) == ["merge.residual.unexplained"]
    assert rep.residual["equivalent_weight"] == pytest.approx(0.4, rel=0.1)
    assert "merge.parent.not_tested" in {f.id for f in rep.findings}


def test_method_that_has_no_signature_is_not_testable(tmp_path, base, parents):
    merged = M.merge_linear([parents["A"], parents["B"]], [0.6, 0.4])
    rep = run_check(tmp_path, merged, _pick(parents, "AB"), base, method="model_stock")
    assert rep.method["result"] == "not testable" and flag_ids(rep) == []


def test_wording_is_neutral(tmp_path, base, parents):
    reports = [
        run_check(tmp_path / "a", _with_undeclared(base, parents, 0.3), _pick(parents, "ABU"), base, undeclared=("U",)),
        run_check(tmp_path / "b", _with_undeclared(base, parents, 0.3), _pick(parents, "ABC"), base, method="ties"),
    ]
    text = " ".join(f"{f.title} {f.detail}" for rep in reports for f in rep.findings).lower()
    text += " ".join(str(rep.to_json()["method"]) + str(rep.to_json()["residual"]["detection_limit"]) for rep in reports).lower()
    for word in ("hidden", "decepti", "malicious", "lie", "intent", "conceal", "secret", "backdoor"):
        assert word not in text.replace("client", ""), word


def test_models_with_no_comparable_tensor(tmp_path):
    a = write_toy_gguf(tmp_path / "a.gguf", seed=0, dtype="F32")
    with open_source(a) as merged, open_source(a) as same, open_source(a) as b:
        rep = check_merge(merged, [ParentSpec("P", same)], base=b)
    # merged == base everywhere: nothing to fit, said instead of numbers
    assert rep.structure["tensors_below_resolution"] == 24 and rep.fit == {}
    assert flag_ids(rep) == ["merge.tensors.none"]
    assert rep.parents[0].status == "inconclusive"


def test_input_validation(tmp_path):
    a = write_toy_gguf(tmp_path / "a.gguf", seed=0, dtype="F32")
    with open_source(a) as src:
        with pytest.raises(ValueError, match="at least one parent"):
            check_merge(src, [])
        with pytest.raises(ValueError, match="distinct"):
            check_merge(src, [ParentSpec("P", src), ParentSpec("P", src)])

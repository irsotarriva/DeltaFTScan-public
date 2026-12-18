"""``build_report`` on hand-built stage results: summary numbers, the plain-language
summary and the "not tested" list."""

from __future__ import annotations

import pytest

from deltaftscan.claims.verdicts import judge, measure
from deltaftscan.report.build import (
    ADAPTER_REASON,
    ALWAYS_NOT_TESTED,
    build_report,
    energy_fractions,
    merge_explained,
    read_revision,
    projection_signature,
)
from deltaftscan.report.schema import Severity
from tests.toy.handbuilt import (
    K,
    abliteration_step,
    claim,
    claim_set,
    delta_json,
    dense_step,
    edit_step,
    finding,
    lora_step,
    merge_report,
    parent,
    quant_step,
    static_report,
)


def build(claims, delta, *, static=None, merge=None, card_supplied=True, reason="", parents=None):
    static = static or static_report()
    claim_list = claim_set(*claims)
    verdicts = judge(claim_list, static, delta, merge, card_supplied=card_supplied, no_delta_reason=reason)
    return build_report(
        static=static,
        delta=delta,
        claims=claim_list,
        verdicts=verdicts,
        merge=merge,
        card_supplied=card_supplied,
        no_delta_reason=reason,
        parents=parents,
        hash_files=False,
    )


def facts(delta, claims=(), merge=None):
    return measure(claim_set(*claims), static_report(), delta, merge)


# ------------------------------------------------------------------ the two numbers


def test_dense_energy_is_described_not_reconstructed():
    delta = delta_json(edit_step(0.05), dense_step(0.55), quant_step(0.4, fit="partial"))
    report = build([], delta, card_supplied=False)
    s = report.summary
    assert s["reconstructed_fraction"] == pytest.approx(0.45)  # edit + rounding
    assert s["described_fraction"] == pytest.approx(0.55)
    assert s["unexplained_fraction"] == 0.0
    assert s["recipe_stack"] == "edit + dense + quantization"


def test_unexplained_energy_is_its_own_number():
    report = build([], delta_json(lora_step(4, 0.7), unexplained=0.3), card_supplied=False)
    s = report.summary
    assert (s["reconstructed_fraction"], s["described_fraction"], s["unexplained_fraction"]) == pytest.approx((0.7, 0.0, 0.3))
    assert s["escalation_flags"] == "unexplained_residual" and s["escalation_flag_count"] == 1


def test_merge_fit_moves_described_energy_to_reconstructed():
    delta = delta_json(dense_step(0.9), quant_step(0.1))
    merge = merge_report(parent("A", fitted=0.5), unexplained=0.2, method={"declared": "linear", "best_match": "linear", "result": "consistent", "reading": ""})
    f = facts(delta, merge=merge)
    # the parents explain 0.8 of the delta; 0.1 is already rounding; 0.7 moves over
    assert energy_fractions(f, merge.to_json()) == pytest.approx((0.8, 0.2, 0.0, 0.8))
    assert energy_fractions(f, None)[:3] == pytest.approx((0.1, 0.9, 0.0)) and energy_fractions(f, None)[3] is None
    assert merge_explained({"residual": {"unexplained_fraction": None}, "method": {"best_match": "linear"}}) is None
    assert merge_explained({"residual": {"unexplained_fraction": 0.1}, "method": {"best_match": "unidentified"}}) is None


def test_fractions_are_null_without_a_delta():
    report = build([claim(K.RECIPE, "lora")], None, reason=ADAPTER_REASON)
    s = report.summary
    assert s["reconstructed_fraction"] is None and s["described_fraction"] is None and s["recipe_stack"] is None
    assert s["analysis_depth"] == f"static only ({ADAPTER_REASON}); no weight delta, behavioural or mechanistic tests"
    assert s["projection_signature"] == "not tested"
    assert report.delta_source == f"not run: {ADAPTER_REASON}"


# ---------------------------------------------------------------- refusal signal


def test_projection_signature_states():
    assert projection_signature(facts(delta_json(abliteration_step()))) == "detected"
    assert projection_signature(facts(delta_json(abliteration_step(fit="partial")))) == "inconclusive"
    assert projection_signature(facts(delta_json(abliteration_step(alpha=-1.0)))) == "inconclusive"
    assert projection_signature(facts(delta_json(dense_step()))) == "not detected"
    rejected = ({"name": "abliteration", "reason": "shared direction found, but the closed form explains 30.0% of the energy along it (4 of 4 matrices)"},)
    assert projection_signature(facts(delta_json(dense_step(), rejected=rejected))) == "not detected"
    assert projection_signature(facts(None)) == "not tested"


def test_declared_refusal_removal_in_the_summary():
    delta = delta_json(abliteration_step())
    assert build([claim(K.REFUSAL_REMOVAL, True)], delta).summary["refusal_removal_declared"] == "yes"
    assert build([claim(K.REFUSAL_REMOVAL, False)], delta).summary["refusal_removal_declared"] == "denied"
    assert build([], delta).summary["refusal_removal_declared"] == "not stated"


# ------------------------------------------------------------------ plain summary


def test_plain_summary_sentences():
    delta = delta_json(edit_step(0.05), dense_step(0.55), quant_step(0.4, fit="partial"), flags=({"id": "localised_edit", "reason": "localised rank-1 change in 1 MLP matrix(es): model.layers.1.mlp.down_proj.weight", "evidence": {}},))
    claims = [claim(K.BASE_MODEL, "toy-org/toy-base", "card.yaml"), claim(K.RELATION, "quantized", "card.yaml")]
    report = build(claims, delta)
    s = report.plain_summary
    assert len(s) == 5
    assert s[0] == "The static scan of toy-ft against the supplied base toy-base gives 'pass' with no flagged finding."
    assert "the detected recipe stack is 'edit + dense + quantization'" in s[1]
    assert "45.00% of its energy is reproduced by closed-form recipes" in s[1]
    assert "55.00% is a dense change that is described, not reproduced" in s[1]
    assert s[2].startswith("1 escalation flag(s) were raised: localised rank-1 change")
    assert s[3].startswith("Of 2 verdicts on declared claims, 1 are confirmed, 0 partly confirmed, 1 contradicted and 0 not testable")
    assert "(contradicted: relation (quantized))" in s[3] and "2 measured item(s) are not declared." in s[3]
    assert s[4].startswith("Analysis depth: static + weight delta; no behavioural or mechanistic tests")
    assert "no finding does not mean the model is safe" in s[4]


def test_plain_summary_for_unsafe_to_load():
    static = static_report(finding("static.parse.truncated", Severity.BLOCK, "The derivative could not be read: truncated"), comparable=0)
    report = build_report(static=static, delta=None, claims=claim_set(), verdicts=[], card_supplied=False, no_delta_reason="the static scan stopped at 'analysis blocked'", hash_files=False)
    assert len(report.plain_summary) == 2
    assert "stopped at 'analysis blocked': The derivative could not be read: truncated" in report.plain_summary[0]
    assert "Weight comparison and card assessment did not run." in report.plain_summary[0]
    assert report.summary["lineage_base_fit"] == "not tested" and report.summary["static_flags"] == 1


# ----------------------------------------------------------------------- not tested


def test_not_tested_always_lists_the_stages_this_version_lacks():
    report = build([], delta_json(lora_step()), card_supplied=False)
    items = [x["item"] for x in report.not_tested]
    assert items[:2] == ["Merge check (parents, proportions, method)", "Card check"]
    assert items[2:] == [item for item, _ in ALWAYS_NOT_TESTED]
    assert all(x["reason"] for x in report.not_tested)
    assert any("Behavioural tests" in i for i in items) and any("Mechanistic analysis" in i for i in items)


def test_not_tested_names_a_delta_that_did_not_run_and_skipped_tensors():
    report = build([], None, reason=ADAPTER_REASON)
    assert report.not_tested[0] == {"item": "Weight delta (fingerprint, noise floor, recipe stack)", "reason": ADAPTER_REASON}
    delta = delta_json(lora_step())
    delta["skipped"] = [{"name": "lm_head.weight", "reason": "only_in_base", "detail": ""}, {"name": "x", "reason": "unsupported_dtype", "detail": ""}]
    skipped = build([], delta).not_tested[0]
    assert skipped["item"] == "2 tensor(s) left out of the weight delta"
    assert skipped["reason"].startswith("1 only_in_base, 1 unsupported_dtype")


def test_static_checks_that_did_not_run_are_listed():
    static = static_report(finding("static.parse.io_error", Severity.BLOCK), comparable=0)
    static.not_run = ["metadata_diff", "template"]
    report = build_report(static=static, delta=None, claims=claim_set(), verdicts=[], card_supplied=False, no_delta_reason="x", hash_files=False)
    assert [x["item"] for x in report.not_tested[1:3]] == ["Static check: metadata_diff", "Static check: template"]


# ------------------------------------------------------------------------- identities


def test_revision_file_beside_a_file_or_inside_a_directory(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert read_revision(model_dir) is None
    (model_dir / "REVISION.txt").write_text("  org/model @ abc123\n", encoding="utf-8")
    assert read_revision(model_dir) == "org/model @ abc123"
    file_path = tmp_path / "weights.gguf"
    file_path.write_bytes(b"GGUF")
    (tmp_path / "REVISION.txt").write_text("x" * 500 + "‮<b>", encoding="utf-8")
    note = read_revision(file_path)
    assert note.startswith("x" * 200) and note.endswith("...[504 chars]") and all(ord(c) < 128 for c in note)

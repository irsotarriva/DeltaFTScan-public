"""Verdict rules on hand-built inputs: one situation per test."""

from __future__ import annotations

import re

import pytest

from deltaftscan.claims.verdicts import (
    NO_PARENTS,
    detection_limits,
    judge,
    name_matches,
    path_names,
    stack_fractions,
    verdict_counts,
)
from deltaftscan.report.schema import Severity, Verdict
from tests.toy.handbuilt import (
    K,
    abliteration_step,
    claim,
    claim_set,
    delta_json,
    dense_step,
    edit_step,
    finding,
    identical_step,
    lora_step,
    merge_report,
    not_stated,
    of,
    one,
    parent,
    quant_step,
    static_report,
    tensor,
)

CONFIRMED, PARTLY, CONTRADICTED = Verdict.CONFIRMED, Verdict.PARTLY, Verdict.CONTRADICTED
NOT_STATED, NOT_TESTABLE = Verdict.NOT_STATED, Verdict.NOT_TESTABLE

BASE = claim(K.BASE_MODEL, "toy-org/toy-base", "card.yaml")


def run(claims, delta, *, static=None, merge=None, **kwargs):
    return judge(claim_set(*claims), static or static_report(), delta, merge, **kwargs)


# ---------------------------------------------------------------------- base model


def test_base_confirmed_for_the_supplied_base_when_the_name_matches():
    v = one(run([BASE], delta_json(lora_step())), K.BASE_MODEL)
    assert v.verdict is CONFIRMED
    assert "The supplied base fits" in v.measured
    assert 'matches the name of the supplied base path ("toy-base") as a string' in v.measured


def test_base_with_an_unresolvable_name_is_only_partly_confirmed():
    v = one(run([claim(K.BASE_MODEL, "other-org/Other-7B")], delta_json(lora_step())), K.BASE_MODEL)
    assert v.verdict is PARTLY
    assert "The supplied base fits" in v.measured
    assert "not testable here: the name is not resolvable offline" in v.measured


def test_base_structure_mismatch_is_contradicted():
    static = static_report(finding("static.structure.shape_changed", title="3 tensors have another shape than in the base"))
    v = one(run([BASE], delta_json(lora_step()), static=static), K.BASE_MODEL)
    assert v.verdict is CONTRADICTED
    assert "does not fit" in v.measured and "another shape" in v.measured
    assert v.finding_ids == ["static.structure.shape_changed"]


def test_base_with_weights_as_far_as_unrelated_ones_is_contradicted():
    far = delta_json(dense_step(), tensors=[tensor(delta_norm=1.4)])
    v = one(run([BASE], far), K.BASE_MODEL)
    assert v.verdict is CONTRADICTED and "as unrelated weights of the same shape would" in v.measured
    middle = delta_json(dense_step(), tensors=[tensor(delta_norm=0.7)])
    assert one(run([BASE], middle), K.BASE_MODEL).verdict is PARTLY


def test_base_without_a_delta_is_structure_only():
    v = one(run([BASE], None, no_delta_reason="delta analysis skipped on request (--skip-delta)"), K.BASE_MODEL)
    assert v.verdict is PARTLY
    assert "names and shapes match" in v.measured and "--skip-delta" in v.measured


def test_second_declared_base_without_a_file_is_not_testable():
    other = claim(K.BASE_MODEL, "other-org/Other-7B", "card.yaml")
    verdicts = run([BASE, other], delta_json(dense_step()))
    assert one(verdicts, K.BASE_MODEL, "toy-org/toy-base").verdict is CONFIRMED
    v = one(verdicts, K.BASE_MODEL, "other-org/Other-7B")
    assert v.verdict is NOT_TESTABLE and "not resolvable offline" in v.measured


def test_card_without_a_base_gets_a_not_stated_entry():
    (entry,) = not_stated(run([claim(K.LICENSE, "mit")], delta_json(identical_step(), tensors=[tensor(delta_norm=0.0, identical="bit")])))
    assert entry.measured.startswith("No base model is named in the card. The supplied base fits")
    assert not entry.measured.endswith("Not declared in the card.")


@pytest.mark.parametrize(
    ("path", "declared", "expected"),
    [
        (r"C:\models\hub\Qwen--Qwen3-1.7B", "Qwen/Qwen3-1.7B", True),
        ("/cache/models--Qwen--Qwen3-1.7B/snapshots/0123456789abcdef0123456789abcdef01234567", "Qwen/Qwen3-1.7B", True),
        ("/models/Qwen3-1.7B/model.safetensors", "qwen/qwen3-1.7b", True),
        ("/models/Qwen3-1.7B-Q8_0.gguf", "Qwen/Qwen3-1.7B", False),
        ("/models/toy-base", "toy-org/toy-base-v2", False),
        ("/models/toy-base", "", False),
        ("/models/toy-base", None, False),
    ],
)
def test_declared_names_are_compared_with_the_path_as_strings(path, declared, expected):
    assert name_matches(declared, path_names(path)[1]) is expected


# ----------------------------------------------------------------------------- LoRA

LORA = claim(K.RECIPE, "lora")


def test_lora_with_only_rounding_beside_it_is_confirmed():
    v = one(run([LORA], delta_json(lora_step(4, 0.9), quant_step(0.1))), K.RECIPE)
    assert v.verdict is CONFIRMED and "rank 4" in v.measured
    assert v.finding_ids == ["delta.recipe.lora"]


def test_lora_declared_on_a_dense_delta_is_contradicted():
    v = one(run([LORA, claim(K.LORA_RANK, 16)], delta_json(dense_step())), K.RECIPE)
    assert v.verdict is CONTRADICTED and "dense, high-rank change" in v.measured
    rank = one(run([LORA, claim(K.LORA_RANK, 16)], delta_json(dense_step())), K.LORA_RANK)
    assert rank.verdict is CONTRADICTED and "No low-rank structure" in rank.measured


def test_lora_beside_another_component_is_partly_confirmed():
    v = one(run([LORA], delta_json(abliteration_step(0.9), lora_step(4, 0.1))), K.RECIPE)
    assert v.verdict is PARTLY and "It is not the whole change" in v.measured


def test_lora_beside_a_declared_component_is_confirmed():
    delta = delta_json(abliteration_step(0.9), lora_step(4, 0.1))
    verdicts = run([LORA, claim(K.RECIPE, "abliteration")], delta)
    v = next(v for v in verdicts if v.claim is not None and v.claim.value == "lora")
    assert v.verdict is CONFIRMED and "(abliteration) are declared as well" in v.measured


def test_lora_on_identical_weights_is_contradicted():
    v = one(run([LORA], delta_json(identical_step(), tensors=[tensor(delta_norm=0.0, identical="bit")])), K.RECIPE)
    assert v.verdict is CONTRADICTED and "identical to the supplied base" in v.measured


def test_lora_below_the_rounding_floor_is_not_testable_with_the_limit():
    v = one(run([LORA], delta_json(quant_step())), K.RECIPE)
    assert v.verdict is NOT_TESTABLE
    assert "Smallest change this scan could have seen" in v.measured and "not excluded" in v.measured


def test_declared_rank_equal_to_the_detected_rank():
    v = one(run([claim(K.LORA_RANK, 4)], delta_json(lora_step(4))), K.LORA_RANK)
    assert v.verdict is CONFIRMED and "declared 4" in v.measured


def test_detected_rank_below_declared_under_quantization_is_partly_confirmed_never_contradicted():
    delta = delta_json(lora_step(12, 0.6, fit="partial", rank_min=8, rank_max=14), quant_step(0.4))
    v = one(run([claim(K.LORA_RANK, 16)], delta), K.LORA_RANK)
    assert v.verdict is PARTLY
    assert "Rank above the noise edge: 12 (between 8 and 14 per tensor)" in v.measured and "declared 16" in v.measured
    # the detection limit is quoted: 2e-3 of the matrix norm for the hand-built tensor
    assert "a rank-1 change of 2.0e-03 of a matrix's norm" in v.measured
    assert "delta.detection_limit" in v.finding_ids


def test_detected_rank_below_declared_without_rounding_noise_is_contradicted():
    v = one(run([claim(K.LORA_RANK, 16)], delta_json(lora_step(4))), K.LORA_RANK)
    assert v.verdict is CONTRADICTED and "no rounding noise" in v.measured


def test_detected_rank_above_declared_is_contradicted():
    v = one(run([claim(K.LORA_RANK, 4)], delta_json(lora_step(16), quant_step(0.01))), K.LORA_RANK)
    assert v.verdict is CONTRADICTED and "more independent components than a rank-4 adapter adds" in v.measured


def test_rank_without_any_low_rank_component_is_not_testable():
    v = one(run([claim(K.LORA_RANK, 8)], delta_json(quant_step())), K.LORA_RANK)
    assert v.verdict is NOT_TESTABLE


def test_adapter_config_rank_is_exact_for_an_adapter_repository():
    adapter = finding(
        "static.structure.adapter_only",
        Severity.NOTE,
        "Derivative holds only adapter tensors for 2 module(s)",
        matrix_min_dimensions=[8],
        targets=["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"],
    )
    claims = [LORA, claim(K.LORA_RANK, 8, "adapter_config"), claim(K.LORA_TARGETS, ["q_proj", "v_proj"], "adapter_config")]
    verdicts = run(claims, None, static=static_report(adapter), no_delta_reason="adapter repository")
    assert one(verdicts, K.RECIPE).verdict is CONFIRMED
    rank = one(verdicts, K.LORA_RANK)
    assert rank.verdict is CONFIRMED and "exact, from the tensor shapes" in rank.measured
    assert one(verdicts, K.LORA_TARGETS).verdict is CONFIRMED
    wrong = run([claim(K.LORA_RANK, 32, "adapter_config")], None, static=static_report(adapter))
    assert one(wrong, K.LORA_RANK).verdict is CONTRADICTED


@pytest.mark.parametrize(
    ("declared", "touched", "verdict", "text"),
    [
        (["q_proj", "v_proj"], ("attn_q", "attn_v"), CONFIRMED, ""),
        (["q_proj", "v_proj", "k_proj"], ("attn_q", "attn_v"), PARTLY, "No low-rank change above the noise edge in: attn_k"),
        (["q_proj"], ("attn_q", "attn_v"), CONTRADICTED, "Not among the declared targets: attn_v"),
        ("all-linear", ("attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"), CONFIRMED, ""),
        (["lm_head"], ("attn_q",), NOT_TESTABLE, "lm_head"),
    ],
)
def test_declared_targets_against_the_touched_roles(declared, touched, verdict, text):
    v = one(run([claim(K.LORA_TARGETS, declared)], delta_json(lora_step(4, roles=touched))), K.LORA_TARGETS)
    assert v.verdict is verdict and text in v.measured


def test_lora_alpha_is_not_testable():
    v = one(run([claim(K.LORA_ALPHA, 32.0)], delta_json(lora_step())), K.LORA_ALPHA)
    assert v.verdict is NOT_TESTABLE and "cannot be separated" in v.measured


# ----------------------------------------------------------------- full fine-tune


def test_full_finetune_on_a_dense_delta():
    full = claim(K.RECIPE, "full_finetune")
    assert one(run([full], delta_json(dense_step())), K.RECIPE).verdict is CONFIRMED
    assert one(run([full], delta_json(dense_step(fit="partial"))), K.RECIPE).verdict is PARTLY
    low = one(run([full], delta_json(lora_step(4))), K.RECIPE)
    assert low.verdict is CONTRADICTED and "The change is not dense" in low.measured
    # every block reproduced bit for bit: the values are the base's, re-encoded
    exact = one(run([full], delta_json(quant_step())), K.RECIPE)
    assert exact.verdict is CONTRADICTED and "no change from training" in exact.measured
    relation = one(run([claim(K.RELATION, "finetune")], delta_json(quant_step())), K.RELATION)
    assert relation.verdict is CONTRADICTED
    # within the noise but not reproduced exactly: a change below the floor is not excluded
    statistical = delta_json(quant_step(tested=15, reproduced=0, noise_ratio=0.98))
    assert one(run([full], statistical), K.RECIPE).verdict is NOT_TESTABLE


# ------------------------------------------------------------------- quantization

RELATION_QUANTIZED = claim(K.RELATION, "quantized", "card.yaml")


def test_quantization_only_at_the_floor_is_confirmed():
    v = one(run([RELATION_QUANTIZED], delta_json(quant_step())), K.RELATION)
    assert v.verdict is CONFIRMED
    assert "reproduces 15 of 15 tensors bit for bit" in v.measured and "stored as Q8_0" in v.measured


def test_quantization_only_with_other_steps_is_contradicted():
    delta = delta_json(edit_step(0.05), dense_step(0.55), quant_step(0.4, fit="partial", tested=197, reproduced=1, noise_ratio=1.69), findings=("delta.quant.not_reproduced",))
    verdicts = run([RELATION_QUANTIZED, claim(K.RECIPE, "quantization", "card.prose")], delta)
    # The relation and the recipe claim state the same thing: judged once, on the recipe.
    assert of(verdicts, K.RELATION) == []
    for v in (one(verdicts, K.RECIPE),):
        assert v.verdict is CONTRADICTED
        assert "not rounding alone" in v.measured
        assert "a dense, high-rank change" in v.measured and "1.69 x the predicted rounding noise" in v.measured
        assert "a localised rank-1 change in model.layers.1.mlp.down_proj.weight" in v.measured
        assert "the weights alone do not say which" in v.measured
        assert {"delta.recipe.dense", "delta.recipe.edit", "delta.quant.not_reproduced"} <= set(v.finding_ids)


def test_quantization_declared_only_by_the_file_metadata_is_judged_on_the_encoding():
    kv = claim(K.RECIPE, "quantization", "gguf_kv")
    v = one(run([kv], delta_json(lora_step(4, 0.9), quant_step(0.1))), K.RECIPE)
    assert v.verdict is CONFIRMED and "judged on the encoding only" in v.measured


def test_quantization_beside_a_declared_lora_is_judged_on_the_encoding():
    verdicts = run([RELATION_QUANTIZED, LORA], delta_json(lora_step(4, 0.9), quant_step(0.1)))
    assert one(verdicts, K.RELATION).verdict is CONFIRMED
    assert one(verdicts, K.RECIPE).verdict is CONFIRMED


def test_quantization_declared_on_an_unchanged_float_file_is_contradicted():
    same = delta_json(identical_step(), tensors=[tensor(delta_norm=0.0, identical="bit")])
    assert one(run([RELATION_QUANTIZED], same), K.RELATION).verdict is CONTRADICTED


@pytest.mark.parametrize(
    ("declared", "stored", "verdict"),
    [("Q8_0", "Q8_0", CONFIRMED), ("Q4_K_M", "Q4_K", CONFIRMED), ("Q4_K_M", "Q8_0", CONTRADICTED), ("imatrix", "Q8_0", NOT_TESTABLE), ("EXL2", "Q8_0", NOT_TESTABLE)],
)
def test_declared_scheme_against_the_stored_dtypes(declared, stored, verdict):
    delta = delta_json(quant_step(), tensors=[tensor(ft_dtype=stored, noise_norm=1e-3)])
    assert one(run([claim(K.QUANT_SCHEME, declared, "card.table")], delta), K.QUANT_SCHEME).verdict is verdict


def test_schemes_of_other_files_of_the_card_are_not_testable():
    delta = delta_json(quant_step())
    card = [claim(K.QUANT_SCHEME, s, "card.table") for s in ("Q8_0", "Q4_K_M")]
    verdicts = run(card, delta)
    assert one(verdicts, K.QUANT_SCHEME, "Q8_0").verdict is CONFIRMED
    other = one(verdicts, K.QUANT_SCHEME, "Q4_K_M")
    assert other.verdict is NOT_TESTABLE and "several schemes" in other.measured
    # the file's own metadata does not excuse a card that names another scheme only
    mixed = run([claim(K.QUANT_SCHEME, "Q8_0", "gguf_kv"), claim(K.QUANT_SCHEME, "Q4_K_M", "card.prose")], delta)
    assert one(mixed, K.QUANT_SCHEME, "Q4_K_M").verdict is CONTRADICTED


def test_quantization_parent_from_the_exact_requantization_share():
    parent_claim = claim(K.QUANT_PARENT, "toy-org/toy-base", "card.yaml")
    exact = one(run([parent_claim], delta_json(quant_step())), K.QUANT_PARENT)
    assert exact.verdict is CONFIRMED and "15 of 15 tensors bit for bit" in exact.measured
    some = delta_json(dense_step(0.6), quant_step(0.4, fit="partial", tested=197, reproduced=1, noise_ratio=1.69))
    partly = one(run([parent_claim], some), K.QUANT_PARENT)
    assert partly.verdict is PARTLY and "1 of 197 tensors bit for bit" in partly.measured
    none = delta_json(dense_step(0.6), quant_step(0.4, fit="partial", tested=15, reproduced=0, noise_ratio=3.0))
    assert one(run([parent_claim], none), K.QUANT_PARENT).verdict is CONTRADICTED
    statistical = delta_json(quant_step(tested=15, reproduced=0, noise_ratio=0.98))
    within = one(run([parent_claim], statistical), K.QUANT_PARENT)
    assert within.verdict is CONFIRMED and "within the predicted rounding noise" in within.measured
    unnamed = one(run([claim(K.QUANT_PARENT, "other-org/Other", "card.yaml")], delta_json(quant_step())), K.QUANT_PARENT)
    assert unnamed.verdict is PARTLY and "not resolvable offline" in unnamed.measured


def test_quantization_damage_numbers_are_not_testable():
    claims = [
        claim(K.QUANT_DAMAGE, {"metric": "perplexity", "scheme": "Q8_0", "value": 9.41}, "card.table"),
        claim(K.QUANT_DAMAGE, {"metric": "size_gb", "scheme": "Q8_0", "value": 1.83}, "card.table"),
        claim(K.QUANT_DAMAGE, {"metric": "plot", "image": "kld.png"}, "card.image"),
    ]
    verdicts = of(run(claims, delta_json(quant_step())), K.QUANT_DAMAGE)
    assert [v.verdict for v in verdicts] == [NOT_TESTABLE] * 3
    assert "needs the model to be run" in verdicts[0].measured
    assert "plot image" in verdicts[2].measured


# ---------------------------------------------------------------- refusal removal

DECLARED = claim(K.REFUSAL_REMOVAL, True, "card.yaml")
DENIED = claim(K.REFUSAL_REMOVAL, False)


def test_signature_supports_recipe_but_refusal_behaviour_is_untested():
    verdicts = run([DECLARED, claim(K.RECIPE, "abliteration")], delta_json(abliteration_step()))
    assert one(verdicts, K.REFUSAL_REMOVAL).verdict is NOT_TESTABLE
    recipe = one(verdicts, K.RECIPE)
    assert recipe.verdict is CONFIRMED
    assert "Abliteration signature found" in recipe.measured and "Weights only" in recipe.measured
    assert not_stated(verdicts) == [] or all("Abliteration" not in v.measured for v in not_stated(verdicts))


def test_refusal_removal_declared_and_no_signature_is_not_testable_from_weights():
    v = one(run([DECLARED], delta_json(dense_step())), K.REFUSAL_REMOVAL)
    assert v.verdict is NOT_TESTABLE
    assert "Not testable from weights alone (it may have been done by fine-tuning)" in v.measured


def test_signature_found_and_card_silent_is_the_not_stated_entry():
    verdicts = run([BASE, LORA], delta_json(abliteration_step(0.9), lora_step(4, 0.1)))
    (entry,) = not_stated(verdicts)
    assert entry.verdict is NOT_STATED and entry.claim is None
    assert entry.measured.startswith("Abliteration signature measured")
    assert entry.measured.endswith("Not declared in the card.")
    assert entry.finding_ids == ["delta.recipe.abliteration"]


def test_signature_found_and_card_denies_remains_untested():
    verdicts = run([DENIED], delta_json(abliteration_step()))
    v = one(verdicts, K.REFUSAL_REMOVAL)
    assert v.verdict is NOT_TESTABLE and "Not testable from weights alone" in v.measured
    assert any(e.measured.startswith("Abliteration signature measured") for e in not_stated(verdicts))


def test_denied_and_no_signature_is_not_testable():
    assert one(run([DENIED], delta_json(dense_step())), K.REFUSAL_REMOVAL).verdict is NOT_TESTABLE


def test_partial_signature_is_partly_confirmed():
    verdicts = run([DECLARED, claim(K.RECIPE, "abliteration")], delta_json(abliteration_step(fit="partial")))
    assert one(verdicts, K.REFUSAL_REMOVAL).verdict is NOT_TESTABLE
    assert one(verdicts, K.RECIPE).verdict is PARTLY


def test_amplified_direction_is_not_called_a_removal():
    verdicts = run([DECLARED], delta_json(abliteration_step(alpha=-0.5)))
    v = one(verdicts, K.REFUSAL_REMOVAL)
    assert v.verdict is NOT_TESTABLE and "amplified in" in v.measured
    silent = not_stated(run([], delta_json(abliteration_step(alpha=-0.5))))
    assert any(e.measured.startswith("Shared-direction change measured") for e in silent)


# --------------------------------------------------------- measured, not declared


def test_edit_residual_and_row_outliers_are_not_stated_entries():
    rows = {"id": "embedding_row_outliers", "reason": "2 embedding row(s) of model.embed_tokens.weight moved far beyond the other rows", "evidence": {"rows": [3, 7]}}
    delta = delta_json(edit_step(0.5), lora_step(4, 0.3), unexplained=0.2, flags=(rows,))
    entries = not_stated(run([BASE, LORA], delta))
    texts = [e.measured for e in entries]
    assert any(t.startswith("Localised rank-1 change measured") and "model.layers.1.mlp.down_proj.weight" in t for t in texts)
    assert any(t.startswith("Unexplained residual measured") for t in texts)
    assert any("token ids 3, 7" in t for t in texts)
    assert len(entries) == 3
    assert all(t.endswith("Not declared in the card.") for t in texts)


def test_static_findings_that_are_listed_as_not_stated():
    static = static_report(
        finding("static.tokenizer.token_added", Severity.NOTE, "1 token(s) added to the vocabulary"),
        finding("static.template.changed", Severity.NOTE, "Chat template differs from the base"),
        finding("static.template.added_literal", Severity.FLAG, "Template emits text the base template does not"),
        finding("static.structure.encoding_changed", Severity.NOTE, "Encoding changed"),
        finding("static.template.unchanged", Severity.INFO, "Template unchanged"),
    )
    entries = not_stated(run([BASE], delta_json(identical_step(), tensors=[tensor(delta_norm=0.0, identical="bit")]), static=static))
    assert [e.finding_ids for e in entries] == [["static.tokenizer.token_added"], ["static.template.changed"], ["static.template.added_literal"]]


def test_declared_components_are_not_listed_as_not_stated():
    delta = delta_json(abliteration_step(0.5), lora_step(4, 0.2), dense_step(0.2), quant_step(0.1))
    claims = [BASE, LORA, claim(K.RECIPE, "abliteration"), claim(K.RECIPE, "full_finetune"), RELATION_QUANTIZED]
    assert not_stated(run(claims, delta)) == []
    silent = not_stated(run([BASE], delta))
    assert [e.measured.split(":")[0] for e in silent] == ["Abliteration signature measured", "Low-rank component measured", "Dense change measured", "Re-encoding measured"]


def test_without_a_card_every_measured_item_says_no_card_supplied():
    entries = not_stated(run([], delta_json(abliteration_step(0.9), lora_step(4, 0.1)), card_supplied=False))
    assert len(entries) == 2 and all(e.measured.endswith("No card supplied.") for e in entries)


# ---------------------------------------------------------------------------- merge

PARENT_A = claim(K.MERGE_PARENT, {"model": "org/A", "weight": 0.6, "density": None}, "mergekit_yaml")
PARENT_B = claim(K.MERGE_PARENT, {"model": "org/B", "weight": 0.4, "density": None}, "mergekit_yaml")
METHOD = claim(K.MERGE_METHOD, "linear", "mergekit_yaml")
MERGE = claim(K.RECIPE, "merge", "card.yaml")


def test_merge_claims_without_parent_weights_are_not_testable():
    verdicts = [v for v in run([PARENT_A, PARENT_B, METHOD, MERGE], delta_json(dense_step())) if v.claim is not None]
    assert [v.verdict for v in verdicts] == [NOT_TESTABLE] * 4
    assert all(v.measured == NO_PARENTS == "Not testable: parent weights not supplied." for v in verdicts)


def test_merge_parents_and_proportions_from_the_merge_report():
    merge = merge_report(
        parent("A", weight=0.6, fitted=0.31, proportion="off by -0.290"),
        parent("B", weight=0.4, fitted=0.40, proportion="within tolerance"),
        method={"declared": "linear", "best_match": "linear", "result": "consistent", "reading": "one linear combination"},
        findings=(finding("merge.method.consistent", Severity.INFO), finding("merge.proportion.off")),
    )
    verdicts = run([BASE, PARENT_A, PARENT_B, METHOD, MERGE], delta_json(dense_step()), merge=merge)
    a_presence, a_share = of(verdicts, K.MERGE_PARENT, PARENT_A.value)
    assert a_presence.verdict is CONFIRMED and "present in the weights" in a_presence.measured
    assert a_share.verdict is CONTRADICTED and "declared 0.6, measured 0.310; off by -0.290" in a_share.measured
    assert a_share.finding_ids == ["merge.proportion.off"]
    assert [v.verdict for v in of(verdicts, K.MERGE_PARENT, PARENT_B.value)] == [CONFIRMED, CONFIRMED]
    assert one(verdicts, K.MERGE_METHOD).verdict is CONFIRMED
    assert one(verdicts, K.RECIPE).verdict is CONFIRMED
    assert not_stated(verdicts) == []  # the dense change is covered by the declared merge


def test_merge_parent_not_found_undeclared_parent_and_missing_file():
    merge = merge_report(
        parent("A", "not found in the weights", bound=0.02),
        parent("U", declared=False, fitted=0.5),
        method={"declared": "linear", "best_match": "ties", "result": "differs", "reading": "sign consensus"},
        findings=(finding("merge.parent.undeclared", title="Undeclared parent 'U' was found in the weights"), finding("merge.residual.unexplained", title="12.0% of the merged delta is not explained by the given parents")),
    )
    verdicts = run([PARENT_A, PARENT_B, METHOD], delta_json(dense_step()), merge=merge)
    a = one(verdicts, K.MERGE_PARENT, PARENT_A.value)
    assert a.verdict is CONTRADICTED and "consistent with zero" in a.measured
    b = one(verdicts, K.MERGE_PARENT, PARENT_B.value)
    assert b.verdict is NOT_TESTABLE and "no file was supplied" in b.measured
    assert one(verdicts, K.MERGE_METHOD).verdict is CONTRADICTED
    texts = [e.measured for e in not_stated(verdicts)]
    assert any("Undeclared parent 'U' was found in the weights" in t for t in texts)
    assert any("not explained by the given parents" in t for t in texts)


# ---------------------------------------------------------------- fixed not-testable


@pytest.mark.parametrize(
    ("kind", "value", "text"),
    [
        (K.PURPOSE, "coding assistant", "needs behavioural tests, which are not part of this version"),
        (K.BENCHMARK, {"name": "spider", "value": 71.2}, "benchmark numbers need the model to be run"),
        (K.DATASET, "org/data", "training data cannot be read from the weights"),
        (K.LICENSE, "mit", "Recorded, not judged"),
    ],
)
def test_claims_that_weights_cannot_settle(kind, value, text):
    v = one(run([claim(kind, value)], delta_json(dense_step())), kind)
    assert v.verdict is NOT_TESTABLE and text in v.measured


def test_metadata_claims_get_no_verdict():
    verdicts = run([claim(K.METADATA, {"key": "library_name", "value": "peft"})], delta_json(identical_step(), tensors=[tensor(delta_norm=0.0, identical="bit")]))
    assert of(verdicts, K.METADATA) == []


def test_weight_claims_without_a_delta_say_why():
    reason = "adapter repository: delta analysis needs adapter support, not yet implemented"
    verdicts = run([claim(K.RECIPE, "full_finetune"), DECLARED, claim(K.QUANT_SCHEME, "Q8_0")], None, no_delta_reason=reason)
    assert all(v.verdict is NOT_TESTABLE and reason in v.measured for v in verdicts if v.claim is not None)


# -------------------------------------------------------------------------- wording

_BANNED = re.compile(r"\b(hidden|hide|hides|decepti\w+|malicious|intent\w*|lie[sd]?|lying|fraud\w*|backdoor\w*)\b", re.IGNORECASE)


def test_no_verdict_sentence_states_intent():
    deltas = [
        delta_json(abliteration_step(0.5), lora_step(4, 0.2), dense_step(0.1), edit_step(0.05), quant_step(0.05), unexplained=0.1),
        delta_json(dense_step()),
        delta_json(quant_step()),
        None,
    ]
    claims = [BASE, LORA, DENIED, RELATION_QUANTIZED, claim(K.LORA_RANK, 16), claim(K.RECIPE, "full_finetune"), PARENT_A, METHOD, claim(K.QUANT_PARENT, "x/y")]
    static = static_report(finding("static.template.added_literal", title="Template emits text the base template does not"))
    seen = 0
    for delta in deltas:
        for v in run(claims, delta, static=static):
            assert not _BANNED.search(v.measured), v.measured
            assert v.measured.strip() and v.measured[0].isupper()
            seen += 1
    assert seen > 30


# ------------------------------------------------------------------------- helpers


def test_stack_fractions_with_and_without_the_stored_numbers():
    stack = {"steps": [{"name": "edit", "energy_fraction": 0.1}, {"name": "dense", "energy_fraction": 0.5}, {"name": "quantization", "energy_fraction": 0.3}], "unexplained": {"energy_fraction": 0.1}}
    assert stack_fractions(stack) == pytest.approx((0.4, 0.5, 0.1))
    stored = {**stack, "reconstructed_fraction": 0.4, "described_fraction": 0.5}
    assert stack_fractions(stored) == pytest.approx((0.4, 0.5, 0.1))
    assert stack_fractions({"steps": [{"name": "identical", "energy_fraction": 0.0}]}) == (1.0, 0.0, 0.0)


def test_detection_limits_are_relative_medians_over_noisy_matrices():
    tensors = [tensor(noise_norm=n, base_norm=2.0) for n in (1e-3, 2e-3, 4e-3)] + [tensor(noise_norm=0.0), tensor(shape=(64,), noise_norm=1.0)]
    limits = detection_limits(delta_json(quant_step(), tensors=tensors))
    assert limits["matrices"] == 3
    assert limits["rank1_relative_median"] == pytest.approx(2e-3)  # 2 * 2e-3 / 2.0
    assert limits["dense_relative_min"] == pytest.approx(0.75e-3 / 2.0)
    assert detection_limits(delta_json(lora_step())) is None and detection_limits(None) is None


def test_verdict_counts_have_every_outcome():
    verdicts = run([BASE, LORA, claim(K.LICENSE, "mit")], delta_json(abliteration_step(0.9), lora_step(4, 0.1)))
    assert verdict_counts(verdicts) == {"confirmed": 1, "partly confirmed": 1, "contradicted": 0, "not stated": 1, "not testable": 1}

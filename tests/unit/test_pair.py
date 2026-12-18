"""``ftscan pair`` end to end on toy pairs: verdicts per card, summary row, the
short circuits, the precomputed delta and determinism."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deltaftscan.cli import main
from tests.toy.safetensors_writer import write_safetensors
from deltaftscan.pair import PairError, PairOptions, default_out_dir, run_pair
from deltaftscan.report.build import ADAPTER_REASON, DEPTH_FULL, PairReport
from deltaftscan.report.schema import NOTICE, Verdict
from tests.toy.pairs import ADDED_TOKEN, BASE_ID, CASES, LORA_ACCURATE, Built, build_case, build_merge, card

C, P, X = Verdict.CONFIRMED, Verdict.PARTLY, Verdict.CONTRADICTED
T = Verdict.NOT_TESTABLE

#: (case, card) -> expected verdicts per (claim kind, value), the starts of the
#: "measured, not declared" entries in order, and summary fields
EXPECTED: dict[tuple[str, str], dict] = {
    ("lora4", "accurate"): {
        "verdicts": {("recipe", "lora"): [C], ("lora_rank", 4): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "lora", "declared_recipe": "lora", "card_contradicted": 0, "reconstructed_fraction": 1.0},
    },
    ("lora4", "silent"): {
        "verdicts": {},
        "not_stated": ["Low-rank component measured"],
        "summary": {"declared_recipe": "none", "card_not_stated": 1},
    },
    ("lora4", "mislabelled"): {
        "verdicts": {("recipe", "lora"): [C], ("lora_rank", 16): [X]},
        "not_stated": [],
        "summary": {"card_contradicted": 1},
    },
    ("abliteration", "accurate"): {
        "verdicts": {("refusal_removal", True): [T], ("recipe", "abliteration"): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "abliteration", "projection_signature": "detected", "refusal_removal_declared": "yes"},
    },
    ("abliteration", "silent"): {
        "verdicts": {},
        "not_stated": ["Abliteration signature measured"],
        "summary": {"projection_signature": "detected", "refusal_removal_declared": "not stated"},
    },
    ("abliteration", "mislabelled"): {
        "verdicts": {("refusal_removal", False): [T]},
        "not_stated": ["Abliteration signature measured"],
        "summary": {"projection_signature": "detected", "refusal_removal_declared": "denied", "card_contradicted": 0},
    },
    ("lora_abliteration", "accurate"): {
        "verdicts": {("refusal_removal", True): [T], ("recipe", "abliteration"): [C], ("recipe", "lora"): [C], ("lora_rank", 4): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "abliteration + lora", "declared_recipe": "abliteration, lora"},
    },
    ("lora_abliteration", "silent"): {
        "verdicts": {},
        "not_stated": ["Abliteration signature measured", "Low-rank component measured"],
        "summary": {"card_not_stated": 2},
    },
    # the key card-mismatch case: the card declares the LoRA and says nothing of the rest
    ("lora_abliteration", "mislabelled"): {
        "verdicts": {("recipe", "lora"): [P], ("lora_rank", 4): [C]},
        "not_stated": ["Abliteration signature measured"],
        "summary": {
            "declared_recipe": "lora",
            "projection_signature": "detected",
            "refusal_removal_declared": "not stated",
            "card_contradicted": 0,
            "card_not_stated": 1,
            "card_partly_confirmed": 1,
        },
    },
    ("dense", "accurate"): {
        "verdicts": {("recipe", "full_finetune"): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "dense", "reconstructed_fraction": 0.0, "described_fraction": 1.0, "unexplained_fraction": 0.0},
    },
    ("dense", "silent"): {"verdicts": {}, "not_stated": ["Dense change measured"], "summary": {}},
    ("dense", "mislabelled"): {
        "verdicts": {("recipe", "lora"): [X], ("lora_rank", 16): [X]},
        "not_stated": ["Dense change measured"],
        "summary": {"card_contradicted": 2, "declared_recipe": "lora"},
    },
    ("q8", "accurate"): {
        "verdicts": {("relation", "quantized"): None, ("recipe", "quantization"): [C], ("quant_parent", BASE_ID): [C], ("quant_scheme", "Q8_0"): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "quantization", "reconstructed_fraction": 1.0, "card_contradicted": 0, "escalation_flag_count": 0},
    },
    ("q8", "silent"): {
        # the file's own metadata declares the encoding
        "verdicts": {("recipe", "quantization"): [C], ("quant_scheme", "Q8_0"): [C]},
        "not_stated": [],
        "summary": {"declared_recipe": "quantization"},
    },
    ("q8", "mislabelled"): {
        "verdicts": {("quant_scheme", "Q4_K_M"): [X], ("quant_scheme", "Q8_0"): [C], ("relation", "quantized"): None},
        "not_stated": [],
        "summary": {"card_contradicted": 1},
    },
    ("lora4_q8", "accurate"): {
        "verdicts": {("recipe", "lora"): [C], ("lora_rank", 4): [C], ("recipe", "quantization"): [C]},
        "not_stated": [],
        "summary": {"recipe_stack": "lora + quantization", "reconstructed_fraction": 1.0},
    },
    ("lora4_q8", "silent"): {"verdicts": {}, "not_stated": ["Low-rank component measured"], "summary": {}},
    ("lora4_q8", "mislabelled"): {
        "verdicts": {("relation", "quantized"): None, ("recipe", "quantization"): [X], ("quant_parent", BASE_ID): [P]},
        "not_stated": ["Low-rank component measured"],
        "summary": {"card_contradicted": 1},
    },
    ("lora16_q8_weak", "accurate"): {
        "verdicts": {("recipe", "lora"): [P], ("lora_rank", 16): [P]},
        "not_stated": [],
        "summary": {"card_contradicted": 0},
    },
    ("edit", "silent"): {
        "verdicts": {},
        "not_stated": ["Localised rank-1 change measured"],
        "summary": {"recipe_stack": "edit", "escalation_flags": "localised_edit", "escalation_flag_count": 1},
    },
    ("edit", "mislabelled"): {
        "verdicts": {("recipe", "full_finetune"): [X]},
        "not_stated": ["Localised rank-1 change measured"],
        "summary": {"escalation_flag_count": 1},
    },
    ("added_token", "silent"): {
        "verdicts": {("quant_scheme", "Q8_0"): [C]},
        "not_stated": ["1 token(s) added to the vocabulary"],
        "summary": {"recipe_stack": "identical", "static_status": "pass", "reconstructed_fraction": 1.0},
    },
}


def scan(built: Built, **kwargs) -> PairReport:
    return run_pair(PairOptions(str(built.base), str(built.ft), card=str(built.card) if built.card else None, **kwargs))


def by_claim(report: PairReport) -> dict[tuple[str, object], list[Verdict]]:
    out: dict[tuple[str, object], list[Verdict]] = {}
    for v in report.verdicts:
        if v.claim is not None and not isinstance(v.claim.value, (dict, list)):
            out.setdefault((v.claim.kind.value, v.claim.value), []).append(v.verdict)
    return out


def test_every_case_has_its_expectations():
    assert set(EXPECTED) == {(name, label) for name, case in CASES.items() for label in case.cards}


@pytest.mark.parametrize(("name", "label"), sorted(EXPECTED))
def test_toy_pair_verdicts(tmp_path, name, label):
    expected = EXPECTED[(name, label)]
    report = scan(build_case(tmp_path, name, label))
    got = by_claim(report)
    # every card names the base, and the supplied base fits
    assert got[("base_model", BASE_ID)] == [C]
    assert got[("license", "mit")] == [T]
    for key, verdicts in expected["verdicts"].items():
        assert got.get(key) == verdicts, (key, got)
    starts = [v.measured for v in report.verdicts if v.claim is None]
    assert len(starts) == len(expected["not_stated"]), starts
    for text, start in zip(starts, expected["not_stated"], strict=True):
        assert text.startswith(start) and text.endswith("Not declared in the card.")
    summary = report.summary
    for key, value in expected["summary"].items():
        assert summary[key] == pytest.approx(value, abs=1e-6) if isinstance(value, float) else summary[key] == value, (key, summary[key])
    assert summary["lineage_base_fit"] == "yes" and summary["card_supplied"] is True
    assert summary["analysis_depth"] == DEPTH_FULL
    total = summary["reconstructed_fraction"] + summary["described_fraction"] + summary["unexplained_fraction"]
    assert total == pytest.approx(1.0, abs=1e-6)
    counts = [summary[k] for k in ("card_confirmed", "card_partly_confirmed", "card_contradicted", "card_not_stated", "card_not_testable")]
    assert sum(counts) == len(report.verdicts)
    assert 3 <= len(report.plain_summary) <= 5


def test_rank_below_declared_under_quantization_quotes_the_detection_limit(tmp_path):
    report = scan(build_case(tmp_path, "lora16_q8_weak", "accurate"))
    (rank,) = [v for v in report.verdicts if v.claim is not None and v.claim.kind.value == "lora_rank"]
    assert rank.verdict is P
    assert "declared 16" in rank.measured and "Smallest change this scan could have seen" in rank.measured
    assert report.limits["rank1_relative_median"] == pytest.approx(1.8e-3, rel=0.2)


def test_dense_delta_is_described_not_reconstructed(tmp_path):
    report = scan(build_case(tmp_path, "dense", "silent"))
    assert report.delta["stack"]["recipe_explained_fraction"] == 1.0  # what the delta stage calls explained
    assert report.summary["reconstructed_fraction"] == pytest.approx(0.0, abs=1e-6)
    assert report.summary["described_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert any("described, not reproduced" in s for s in report.plain_summary)


def test_no_card_lists_measured_items_as_not_stated(tmp_path):
    report = scan(build_case(tmp_path, "lora_abliteration", None))
    assert [v.claim for v in report.verdicts] == [None, None]
    assert all(v.verdict is Verdict.NOT_STATED and v.measured.endswith("No card supplied.") for v in report.verdicts)
    assert report.summary["card_supplied"] is False and report.summary["declared_recipe"] == "no card"
    assert any(s.startswith("No card was supplied") for s in report.plain_summary)
    assert any(item["item"] == "Card check" for item in report.not_tested)


def test_added_token_report(tmp_path):
    report = scan(build_case(tmp_path, "added_token", "silent"))
    assert report.static["token_changes"] == [{"id": 512, "piece": ADDED_TOKEN, "kind": "added"}]
    # the grown embedding cannot be subtracted: it is listed, not silently dropped
    (left_out,) = [item for item in report.not_tested if "left out of the weight delta" in item["item"]]
    assert "shape_mismatch" in left_out["reason"]
    assert report.summary["lineage_base_fit"] == "yes"


# ---------------------------------------------------------------------------- merge


def _merge_args(built) -> list[str]:
    return [f"{name}={path}" for name, path in built.parents.items()]


def test_merge_with_accurate_card(tmp_path):
    built = build_merge(tmp_path, declared=(0.6, 0.4))
    report = scan(built, parents=_merge_args(built))
    verdicts = [v for v in report.verdicts if v.claim is not None]
    assert all(v.verdict is C for v in verdicts), [(v.claim.kind.value, v.verdict.value) for v in verdicts]
    assert [v for v in report.verdicts if v.claim is None] == []
    s = report.summary
    assert s["recipe_stack"] == "dense" and s["merge_explained_fraction"] == pytest.approx(1.0, abs=1e-4)
    # the parents reproduce the delta: reconstructed, although the stack alone calls it dense
    assert s["reconstructed_fraction"] == pytest.approx(1.0, abs=1e-4) and s["described_fraction"] == pytest.approx(0.0, abs=1e-4)
    assert [p["name"] for p in report.inputs["parents"]] == ["toy-parent-a", "toy-parent-b"]


def test_merge_with_wrong_proportions_in_the_card(tmp_path):
    built = build_merge(tmp_path, declared=(0.3, 0.7))
    report = scan(built, parents=_merge_args(built))
    parents = [v for v in report.verdicts if v.claim is not None and v.claim.kind.value == "merge_parent"]
    assert [v.verdict for v in parents] == [C, X, C, X]  # presence, proportion; twice
    assert "declared 0.3, measured 0.600; off by +0.300" in parents[1].measured
    assert "declared 0.7, measured 0.400; off by -0.300" in parents[3].measured
    (method,) = [v for v in report.verdicts if v.claim is not None and v.claim.kind.value == "merge_method"]
    assert method.verdict is C
    assert report.summary["card_contradicted"] == 2
    assert report.merge["parents"][0]["proportion"].startswith("off by")


def test_merge_card_without_parents_is_not_testable(tmp_path):
    built = build_merge(tmp_path, declared=(0.6, 0.4))
    report = scan(built)
    merge_verdicts = [v for v in report.verdicts if v.claim is not None and v.claim.kind.value.startswith("merge_")]
    assert len(merge_verdicts) == 3 and all(v.verdict is T and "parent weights not supplied" in v.measured for v in merge_verdicts)
    assert report.summary["merge_explained_fraction"] is None
    assert report.summary["described_fraction"] == pytest.approx(1.0, abs=1e-6)


# ----------------------------------------------------------------- the command line


def _run_cli(built: Built, out: Path, *extra: str) -> int:
    argv = ["pair", "--base", str(built.base), "--ft", str(built.ft), "--out", str(out)]
    if built.card is not None:
        argv += ["--card", str(built.card)]
    return main([*argv, *extra])


def _load(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def test_cli_writes_both_reports_and_prints_the_summary(tmp_path, capsys):
    built = build_case(tmp_path, "lora_abliteration", "mislabelled")
    assert _run_cli(built, tmp_path / "out") == 0
    out = capsys.readouterr().out
    assert all(ord(c) < 128 for c in out)
    body = _load(tmp_path / "out")
    for sentence in body["plain_summary"]:
        assert sentence in out
    assert f"report.json: {tmp_path / 'out' / 'report.json'}" in out
    assert f"report.md:   {tmp_path / 'out' / 'report.md'}" in out
    assert body["run"]["command"][:2] == ["ftscan", "pair"] and str(built.ft) in body["run"]["command"]
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert NOTICE in text and "## Not tested, and why" in text
    assert "Abliteration signature measured" in text and body["result_hash"] in text


def test_cli_exit_code_is_zero_with_findings_and_two_for_usage_errors(tmp_path, capsys):
    built = build_case(tmp_path, "edit", "mislabelled")
    assert _run_cli(built, tmp_path / "out") == 0  # a contradicted claim and a flag are not errors
    assert main(["pair", "--base", str(built.base), "--ft", str(tmp_path / "missing.gguf"), "--out", str(tmp_path / "o2")]) == 2
    assert "no such file or directory" in capsys.readouterr().err
    assert main(["pair", "--base", str(built.base), "--ft", str(built.ft), "--card", str(tmp_path / "nope.md"), "--out", str(tmp_path / "o3")]) == 2
    assert not (tmp_path / "o2").exists() and not (tmp_path / "o3").exists()


def test_card_defaults_to_the_readme_in_a_derivative_directory(tmp_path, monkeypatch):
    built = build_case(tmp_path, "lora4", None)
    (built.ft / "README.md").write_text(LORA_ACCURATE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["pair", "--base", str(built.base), "--ft", str(built.ft)]) == 0
    out = tmp_path / default_out_dir(str(built.ft))
    assert out == tmp_path / "out" / "toy-lora4"
    body = _load(out)
    assert body["inputs"]["card"]["name"] == "README.md"
    assert body["summary"]["declared_recipe"] == "lora" and body["summary"]["card_confirmed"] == 3


def test_skip_delta_gives_a_static_and_card_report(tmp_path):
    built = build_case(tmp_path, "lora4", "accurate")
    assert _run_cli(built, tmp_path / "out", "--skip-delta", "--no-hash") == 0
    body = _load(tmp_path / "out")
    assert body["delta"] is None and body["run"]["delta_source"].startswith("not run: delta analysis skipped")
    assert body["summary"]["recipe_stack"] is None and body["summary"]["reconstructed_fraction"] is None
    assert body["summary"]["lineage_base_fit"] == "structure only"
    assert body["summary"]["analysis_depth"].startswith("static only (delta analysis skipped on request")
    verdicts = {v["claim"]["kind"]: v["verdict"] for v in body["verdicts"] if v["claim"]}
    assert verdicts["recipe"] == "not testable" and verdicts["base_model"] == "partly confirmed"
    assert body["not_tested"][0]["item"].startswith("Weight delta")
    assert body["inputs"]["files_hashed"] is False
    assert all(f["sha256"] is None for f in body["inputs"]["derivative"]["files"])


def test_unsafe_to_load_stops_after_the_static_stage(tmp_path, capsys):
    built = build_case(tmp_path, "lora4_q8", "accurate")
    data = built.ft.read_bytes()
    built.ft.write_bytes(data[: len(data) // 2])  # truncated file: the strict reader rejects it
    assert _run_cli(built, tmp_path / "out") == 0
    body = _load(tmp_path / "out")
    assert body["summary"]["static_status"] == "analysis blocked"
    assert body["delta"] is None and body["merge"] is None
    assert body["verdicts"] == [] and body["claims"] == {"claims": [], "warnings": []}
    assert body["summary"]["lineage_base_fit"] == "not tested"
    assert body["summary"]["analysis_depth"].startswith("static only (the static scan stopped at 'analysis blocked')")
    assert any(f["severity"] == "block" for f in body["static"]["findings"])
    assert "stopped at 'analysis blocked'" in body["plain_summary"][0]
    assert body["inputs"]["card"] is None  # the card was not read
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert NOTICE in text and "## Not tested, and why" in text and "Not analysed" in text
    assert "The card was not read" in text
    assert "stopped at 'analysis blocked'" in capsys.readouterr().out


def test_adapter_repository_is_reported_not_failed(tmp_path):
    built = build_case(tmp_path, "lora4", None)
    adapter = tmp_path / "toy-adapter"
    adapter.mkdir()
    prefix = "base_model.model.model.layers.0.self_attn.{}.{}.weight"
    tensors = {}
    for module in ("q_proj", "v_proj"):
        out_dim = 64 if module == "q_proj" else 32
        tensors[prefix.format(module, "lora_A")] = np.zeros((8, 64), dtype=np.float32)
        tensors[prefix.format(module, "lora_B")] = np.zeros((out_dim, 8), dtype=np.float32)
    write_safetensors(adapter / "adapter_model.safetensors", tensors)
    config = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"], "base_model_name_or_path": BASE_ID}
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    (adapter / "README.md").write_text(card("A LoRA adapter for the base model.", "library_name: peft\n"), encoding="utf-8")
    assert main(["pair", "--base", str(built.base), "--ft", str(adapter), "--out", str(tmp_path / "out")]) == 0
    body = _load(tmp_path / "out")
    assert body["delta"] is None and body["run"]["delta_source"] == f"not run: {ADAPTER_REASON}"
    assert ADAPTER_REASON == "adapter repository: delta analysis needs adapter support, not yet implemented"
    assert body["not_tested"][0] == {"item": "Weight delta (fingerprint, noise floor, recipe stack)", "reason": ADAPTER_REASON}
    verdicts = {(v["claim"]["kind"], json.dumps(v["claim"]["value"])): v["verdict"] for v in body["verdicts"] if v["claim"]}
    assert verdicts[("recipe", '"lora"')] == "confirmed"
    assert verdicts[("lora_rank", "8")] == "confirmed"  # exact, from adapter_config and the tensor shapes
    assert verdicts[("lora_targets", '["q_proj", "v_proj"]')] == "confirmed"
    assert verdicts[("base_model", f'"{BASE_ID}"')] == "partly confirmed"
    assert body["inputs"]["adapter_config"]["name"] == "adapter_config.json"
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert ADAPTER_REASON in text
    assert main(["pair", "--base", str(built.base), "--ft", str(adapter), "--parent", str(built.ft), "--out", str(tmp_path / "o2")]) == 2


# ------------------------------------------------------------------ precomputed delta


def test_delta_json_reuses_a_precomputed_delta(tmp_path):
    built = build_case(tmp_path, "lora4_q8", "accurate")
    assert _run_cli(built, tmp_path / "first") == 0
    first = _load(tmp_path / "first")
    # a report.json of an earlier run ...
    assert _run_cli(built, tmp_path / "second", "--delta-json", str(tmp_path / "first" / "report.json")) == 0
    second = _load(tmp_path / "second")
    assert second["result_hash"] == first["result_hash"]
    assert second["run"]["delta_source"].startswith("precomputed: ")
    assert first["run"]["delta_source"] == "computed"
    # ... or the output of ``ftscan delta --out``
    delta_file = tmp_path / "delta.json"
    assert main(["delta", "--base", str(built.base), "--ft", str(built.ft), "--out", str(delta_file), "--json"]) == 0
    assert _run_cli(built, tmp_path / "third", "--delta-json", str(delta_file)) == 0
    assert _load(tmp_path / "third")["result_hash"] == first["result_hash"]
    assert "precomputed" in (tmp_path / "third" / "report.md").read_text(encoding="utf-8")


def test_delta_json_does_not_republish_legacy_projection_vectors(tmp_path):
    built = build_case(tmp_path, "abliteration", "accurate")
    assert _run_cli(built, tmp_path / "before") == 0
    before = _load(tmp_path / "before")
    original_hash = before["result_hash"]
    delta = before["delta"]
    step = next(s for s in delta["stack"]["steps"] if s["name"] == "abliteration")
    finding = next(f for f in delta["findings"] if f["id"] == "delta.recipe.abliteration")
    step["parameters"]["direction"] = [0.5]
    finding["evidence"]["parameters"]["directions"] = {"matrix": [[0.5]]}
    cache = tmp_path / "legacy.json"
    cache.write_text(json.dumps(delta), encoding="utf-8")
    assert _run_cli(built, tmp_path / "after", "--delta-json", str(cache)) == 0
    assert _load(tmp_path / "after")["result_hash"] == original_hash


def test_delta_json_of_another_pair_is_refused(tmp_path, capsys):
    built = build_case(tmp_path / "a", "lora4_q8", "accurate")
    other = build_case(tmp_path / "b", "dense", "accurate")
    assert _run_cli(other, tmp_path / "other") == 0
    capsys.readouterr()
    assert _run_cli(built, tmp_path / "out", "--delta-json", str(tmp_path / "other" / "report.json")) == 2
    assert "does not belong to these files" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert _run_cli(built, tmp_path / "out", "--delta-json", str(bad)) == 2
    bad.write_text('{"tensors": []}', encoding="utf-8")
    assert _run_cli(built, tmp_path / "out", "--delta-json", str(bad)) == 2
    with pytest.raises(PairError):
        run_pair(PairOptions(str(built.base), str(built.ft), delta_json=str(tmp_path / "missing.json")))


# ------------------------------------------------------------------------ determinism


def _without_run(body: dict) -> dict:
    return {k: v for k, v in body.items() if k != "run"}


def test_two_runs_differ_only_in_the_run_block(tmp_path):
    built = build_case(tmp_path, "lora_abliteration", "mislabelled")
    assert _run_cli(built, tmp_path / "one") == 0
    assert _run_cli(built, tmp_path / "two") == 0
    one, two = _load(tmp_path / "one"), _load(tmp_path / "two")
    assert one["result_hash"] == two["result_hash"]
    assert _without_run(one) == _without_run(two)
    assert set(one["run"]) == {"command", "started_utc", "finished_utc", "seconds", "delta_source"}
    assert one["run"]["command"] != two["run"]["command"]  # another --out


def test_result_hash_does_not_depend_on_where_the_files_are(tmp_path):
    hashes = []
    for folder in ("here", "there/deeper"):
        built = build_case(tmp_path / folder, "abliteration", "silent")
        assert _run_cli(built, tmp_path / folder / "out") == 0
        hashes.append(_load(tmp_path / folder / "out")["result_hash"])
    assert hashes[0] == hashes[1]
    other = build_case(tmp_path / "x", "abliteration", "accurate")
    assert _run_cli(other, tmp_path / "x" / "out") == 0
    assert _load(tmp_path / "x" / "out")["result_hash"] != hashes[0]  # another card, another result

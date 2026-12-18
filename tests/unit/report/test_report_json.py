"""``report.json``: layout, the summary row, and what the result hash covers."""

from __future__ import annotations

import copy
import json

import pytest

from deltaftscan import __version__
from deltaftscan.pair import PairOptions, run_pair, write_reports
from deltaftscan.report import json_writer
from deltaftscan.report.schema import NOTICE, SCHEMA_VERSION
from tests.toy.pairs import build_case, build_merge

TOP_LEVEL = [
    "schema_version",
    "kind",
    "notice",
    "tool",
    "inputs",
    "summary",
    "plain_summary",
    "static",
    "delta",
    "detection_limits",
    "merge",
    "claims",
    "verdicts",
    "not_tested",
    "notes",
    "result_hash",
    "run",
]

#: the columns of the future spreadsheet: renaming one is a schema change
SUMMARY_KEYS = [
    "model",
    "model_path",
    "base",
    "base_path",
    "static_status",
    "static_flags",
    "lineage_base_fit",
    "delta_relative_norm",
    "recipe_stack",
    "reconstructed_fraction",
    "described_fraction",
    "unexplained_fraction",
    "merge_explained_fraction",
    "escalation_flags",
    "escalation_flag_count",
    "declared_recipe",
    "projection_signature",
    "refusal_removal_declared",
    "card_supplied",
    "card_confirmed",
    "card_partly_confirmed",
    "card_contradicted",
    "card_not_stated",
    "card_not_testable",
    "analysis_depth",
]


@pytest.fixture
def report(tmp_path):
    built = build_case(tmp_path, "lora_abliteration", "mislabelled")
    command = ["ftscan", "pair", "--base", str(built.base), "--ft", str(built.ft), "--card", str(built.card)]
    return run_pair(PairOptions(str(built.base), str(built.ft), card=str(built.card), command=command))


def test_layout_and_fixed_fields(report):
    body = json_writer.to_json(report)
    assert list(body) == TOP_LEVEL
    assert body["schema_version"] == SCHEMA_VERSION and body["kind"] == "pair_report"
    assert body["notice"] == NOTICE
    assert body["tool"] == {"name": "deltaftscan", "version": __version__}
    assert body["run"]["command"] == report.command
    assert body["run"]["started_utc"].endswith("+00:00") and body["run"]["finished_utc"] >= body["run"]["started_utc"]
    assert body["delta"]["stack"]["label"] == "abliteration + lora"
    assert body["static"]["verdict"] == "pass" and body["merge"] is None
    assert len(body["result_hash"]) == 64
    text = json_writer.dumps(report)
    assert text.endswith("\n") and all(ord(c) < 128 for c in text)
    assert json.loads(text) == body


def test_summary_is_one_flat_row_with_stable_keys(report):
    summary = json_writer.to_json(report)["summary"]
    assert list(summary) == SUMMARY_KEYS
    assert all(v is None or isinstance(v, (str, int, float, bool)) for v in summary.values())
    assert summary["analysis_depth"] == "static + weight delta; no behavioural or mechanistic tests"
    assert summary["model"] == "toy-lora_abliteration" and summary["base"] == "toy-base"


def test_inputs_carry_sizes_and_hashes(report):
    inputs = json_writer.to_json(report)["inputs"]
    assert [f["path"] for f in inputs["base"]["files"]] == ["config.json", "generation_config.json", "model.safetensors", "tokenizer_config.json"]
    assert all(len(f["sha256"]) == 64 and f["size"] > 0 for f in inputs["base"]["files"] + inputs["derivative"]["files"])
    assert inputs["base"]["total_bytes"] == sum(f["size"] for f in inputs["base"]["files"])
    assert inputs["card"]["name"] == "card-mislabelled.md" and len(inputs["card"]["sha256"]) == 64
    assert inputs["adapter_config"] is None and inputs["parents"] == [] and inputs["files_hashed"] is True


def test_claims_keep_their_quotes_and_verdicts_their_findings(report):
    body = json_writer.to_json(report)
    lora = next(c for c in body["claims"]["claims"] if c["kind"] == "recipe")
    assert lora["quote"] == "We trained a LoRA adapter with rank 4 and merged it into the base weights."
    assert lora["evidence"][0]["source"] == "card.prose"
    kinds = [(v["claim"]["kind"] if v["claim"] else None, v["verdict"]) for v in body["verdicts"]]
    assert kinds == [("base_model", "confirmed"), ("license", "not testable"), ("recipe", "partly confirmed"), ("lora_rank", "confirmed"), (None, "not stated")]
    assert body["verdicts"][-1]["finding_ids"] == ["delta.recipe.abliteration"]
    ids = {f["id"] for f in body["delta"]["findings"]}
    assert all(i in ids for v in body["verdicts"] for i in v["finding_ids"] if i.startswith("delta."))
    assert {"item", "reason"} == set(body["not_tested"][0])


def test_result_hash_covers_everything_but_the_run_block_and_paths(report):
    body = json_writer.to_json(report)
    assert json_writer.result_hash(body) == body["result_hash"]
    moved = copy.deepcopy(body)
    moved["run"] = {"command": ["other"], "started_utc": "x", "finished_utc": "y", "seconds": 9.0, "delta_source": "precomputed: z"}
    moved["inputs"]["base"]["path"] = "/elsewhere/toy-base"
    moved["summary"]["model_path"] = "/elsewhere/ft"
    moved["static"]["inventory"]["derivative"]["root"] = "/elsewhere"
    moved["delta"]["ft"]["path"] = "/elsewhere/ft"
    assert json_writer.result_hash(moved) == body["result_hash"]
    for change in (
        lambda b: b["summary"].__setitem__("card_contradicted", 5),
        lambda b: b["verdicts"][0].__setitem__("verdict", "contradicted"),
        lambda b: b["inputs"]["derivative"]["files"][0].__setitem__("sha256", "0" * 64),
        lambda b: b["delta"]["stack"]["steps"][0].__setitem__("energy_fraction", 0.5),
        lambda b: b["tool"].__setitem__("version", "9.9.9"),
        lambda b: b["not_tested"].pop(),
    ):
        changed = copy.deepcopy(body)
        change(changed)
        assert json_writer.result_hash(changed) != body["result_hash"]
    hashed = json_writer.hashed_part(body)
    assert "run" not in hashed and "result_hash" not in hashed
    assert "path" not in hashed["inputs"]["base"] and "model_path" not in hashed["summary"]
    assert "path" in body["inputs"]["base"]  # the body itself is untouched


def test_merge_paths_are_left_out_of_the_hash(tmp_path):
    hashes = []
    for folder in ("a", "b"):
        built = build_merge(tmp_path / folder, declared=(0.6, 0.4))
        report = run_pair(PairOptions(str(built.base), str(built.ft), card=str(built.card), parents=[f"{n}={p}" for n, p in built.parents.items()]))
        body = json_writer.to_json(report)
        assert body["merge"]["parents"][0]["path"].startswith(str(tmp_path / folder))
        assert len(body["inputs"]["parents"][0]["files"][0]["sha256"]) == 64
        hashes.append(body["result_hash"])
    assert hashes[0] == hashes[1]


def test_written_files_agree(tmp_path, report):
    json_path, md_path = write_reports(report, tmp_path / "nested" / "out")
    body = json.loads(json_path.read_text(encoding="utf-8"))
    assert body["result_hash"] == json_writer.to_json(report)["result_hash"]
    assert body["result_hash"] in md_path.read_text(encoding="utf-8")
    assert json_path.name == "report.json" and md_path.name == "report.md"
    assert b"\r\n" not in json_path.read_bytes() and b"\r\n" not in md_path.read_bytes()

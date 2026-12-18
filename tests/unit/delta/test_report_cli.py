"""``analyze_delta`` report, determinism and the ``ftscan delta`` subcommand."""

from __future__ import annotations

import json

import numpy as np
import pytest

from deltaftscan.cli import main
from deltaftscan.delta import DeltaReport, analyze_delta
from deltaftscan.delta.cli import format_table, format_text
from deltaftscan.io import open_source
from deltaftscan.report.schema import SCHEMA_VERSION
from tests.toy import derive
from tests.toy.models import ToyConfig, toy_weights, write_toy_gguf, write_toy_safetensors
from tests.unit.delta.conftest import write_model

EMBED = "model.embed_tokens.weight"


@pytest.fixture
def stacked(base_weights):
    """Rank-4 LoRA on q and v, then an abliteration."""
    return derive.abliterate(derive.merged_lora(base_weights, 4), derive.random_direction(64, 1), 1.0)


def test_report_json_shape(analyze, stacked):
    report = analyze(stacked, ft="q8")
    assert isinstance(report, DeltaReport) and report.seconds > 0
    js = report.to_json()
    text = json.dumps(js, allow_nan=False)  # strictly valid JSON
    assert json.loads(text) == js
    assert js["schema_version"] == SCHEMA_VERSION and js["confidence"] == "weight-level only"
    assert js["summary"] == {
        "recipe": "abliteration + lora + quantization",
        "recipe_explained_fraction": 1.0,
        "escalation_flags": [],
        "tensors_compared": 24,
        "tensors_skipped": 0,
        "tensors_bit_identical": 9,
        "tensors_value_identical": 0,
    }
    assert [s["name"] for s in js["stack"]["steps"]] == ["abliteration", "lora", "quantization"]
    assert set(js["stack"]["steps"][0]) == {
        "name", "fit", "parameters", "explained_energy", "residual", "notes", "energy", "energy_fraction",
    }  # fmt: skip
    assert js["stack"]["unexplained"]["energy"] == 0.0
    t = next(t for t in js["tensors"] if t["name"] == EMBED)
    assert t["role"] == "embed" and t["layer"] is None and t["shape"] == [512, 64]
    assert t["base_dtype"] == "F32" and t["ft_dtype"] == "Q8_0" and t["identical"] == "no"
    assert len(t["singular_values_top"]) == 8 and t["n_above_edge"] == 1
    assert t["min_detectable_rank1_norm"] > 0 and t["min_detectable_dense_norm"] > 0
    assert t["exact"]["direction"] == "base->ft" and t["exact"]["scheme"] == "Q8_0"
    assert "left" not in t and "direction" not in t
    # aggregates: every layer, every role, and the layer x role grid
    agg = js["aggregates"]
    assert list(agg["by_layer"]) == ["-", "0", "1"]
    assert set(agg["by_role"]) == {"embed", "norm", "attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"}
    assert sum(c["energy_share"] for c in agg["by_layer"].values()) == pytest.approx(1.0)
    assert sum(c["energy_share"] for c in agg["by_role"].values()) == pytest.approx(1.0)
    assert agg["grid"]["1"]["attn_q"]["rel_norm"] == pytest.approx(0.05, rel=0.02)
    assert agg["grid"]["1"]["norm"]["tensors"] == 4 and agg["grid"]["1"]["norm"]["delta_energy"] == 0.0
    # findings follow the shared schema
    for f in report.findings:
        assert f.id.startswith("delta.") and f.stage == "delta" and f.method.startswith("delta@")
        assert f.confidence.value == "weight-level only"
        json.dumps(f.to_json(), allow_nan=False)
    assert [f.id for f in report.findings] == [
        "delta.recipe.abliteration",
        "delta.recipe.lora",
        "delta.recipe.quantization",
        "delta.quant.not_reproduced",
        "delta.detection_limit",
    ]
    wording = json.dumps(js).lower()
    assert not any(word in wording for word in ("hidden", "deceptive", "malicious"))


def test_exact_report_has_no_non_finite_numbers(analyze, stacked):
    # no noise predicted for norm vectors that are identical; ratios would be infinite
    report = analyze(stacked, ft="f32")
    json.dumps(report.to_json(), allow_nan=False)
    json.dumps(report.rounded(), allow_nan=False)


@pytest.mark.parametrize("encoding", ["f32", "q8", "bf16"])
def test_two_runs_give_identical_rounded_json(tmp_path, base_weights, stacked, encoding):
    ft = derive.shift_embedding_rows(derive.rank1_edit(stacked, 1, "mlp_up", scale=0.02), [3])
    base_path = write_model(tmp_path, "base", base_weights, "f32")
    ft_path = write_model(tmp_path, "ft", ft, encoding)
    results = []
    for _ in range(2):
        with open_source(base_path) as b, open_source(ft_path) as f:
            report = analyze_delta(b, f)
        results.append((json.dumps(report.rounded(), sort_keys=True), report.result_hash()))
    assert results[0] == results[1]
    assert len(results[0][1]) == 64
    # a different chunking of the big tensor does not change the rounded result
    with open_source(base_path) as b, open_source(ft_path) as f:
        chunked = analyze_delta(b, f, max_elements=64 * 50)
    assert chunked.result_hash() == results[0][1]


def test_result_hash_ignores_paths(tmp_path, base_weights, stacked):
    hashes = []
    for name in ("one", "two"):
        root = tmp_path / name
        root.mkdir()
        with open_source(write_model(root, "base", base_weights, "bf16")) as b, open_source(
            write_model(root, "ft", stacked, "q8")
        ) as f:
            hashes.append(analyze_delta(b, f).result_hash())
    assert hashes[0] == hashes[1]


def test_head_rank_limits_what_a_recipe_can_take(analyze, base_weights):
    ft = derive.merged_lora(base_weights, 16, roles=("attn_q", "attn_v"))
    report = analyze(ft, ft="f32", head_rank=8)
    assert all(fp.head_sv.size <= 8 for fp in report.tensors if fp.head_sv is not None)
    assert report.tensor("model.layers.0.self_attn.q_proj.weight").n_above_edge == 16
    # only 8 of 16 components are cached: no rank-16 LoRA can be credited; the energy
    # is still accounted for (here as a dense change confined to q and v)
    assert report.stack.step("lora") is None
    steps = sum(s.energy for s in report.stack.steps)
    assert steps + report.stack.unexplained_energy == pytest.approx(report.stack.total_energy)


def test_tied_output_matrix_missing_on_one_side(tmp_path):
    untied = ToyConfig(tie_embeddings=False)
    weights = toy_weights(0, untied)
    weights["lm_head.weight"] = weights[EMBED]  # stored twice, as the official safetensors do
    base = write_toy_safetensors(tmp_path / "base", weights=weights, config=untied, dtype="BF16")
    tied = {k: v for k, v in weights.items() if k != "lm_head.weight"}
    ft = write_toy_gguf(tmp_path / "ft.gguf", weights=tied, dtype="Q8_0")
    with open_source(base) as b, open_source(ft) as f:
        report = analyze_delta(b, f)
    (skipped,) = report.skipped
    assert skipped.name == "lm_head.weight" and skipped.reason == "only_in_base"
    assert "same bytes as model.embed_tokens.weight" in skipped.detail
    note = next(x for x in report.findings if x.id == "delta.skipped")
    assert note.severity.value == "note" and note.evidence["reasons"] == {"only_in_base": 1}
    assert report.to_json()["summary"]["tensors_skipped"] == 1


# ---------------------------------------------------------------------------- CLI


def test_cli_text(tmp_path, base_weights, stacked, capsys):
    base_path = write_model(tmp_path, "base", base_weights, "f32")
    ft_path = write_model(tmp_path, "ft", stacked, "q8")
    assert main(["delta", "--base", str(base_path), "--ft", str(ft_path)]) == 0
    out = capsys.readouterr().out
    out.encode("ascii")  # console may be cp932
    lines = out.splitlines()
    header = next(line for line in lines if line.lstrip().startswith("layer"))
    assert header.split() == ["layer", "attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down", "norm"]
    row0 = lines[lines.index(header) + 1].split()
    assert row0[0] == "0" and row0[1].startswith("5.0e-02/") and row0[-1] == "0" and len(row0) == 9
    assert any(line.startswith("embed (outside the blocks): 1.2e-01/") for line in lines)
    assert "recipe stack: abliteration + lora + quantization" in out
    assert "  1. abliteration: fit yes" in out and "  2. lora: fit yes" in out and "       rank: 4" in out
    assert "recipe-explained fraction: 1.000000" in out
    assert "escalation flags: 0" in out and "weight-level only" in out


def test_cli_json_and_out(tmp_path, base_weights, capsys):
    base_path = write_model(tmp_path, "base", base_weights, "f32")
    ft_path = write_model(tmp_path, "ft", derive.rank1_edit(base_weights, 1), "q8")
    out_file = tmp_path / "delta.json"
    assert main(["delta", "--base", str(base_path), "--ft", str(ft_path), "--json", "--out", str(out_file)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out_file.read_text(encoding="utf-8"))
    assert printed["summary"]["recipe"] == "edit + quantization"
    assert printed["summary"]["escalation_flags"] == ["localised_edit"]
    assert printed["stack"]["escalation_flags"][0]["id"] == "localised_edit"


def test_cli_text_shows_flags_and_unexplained(tmp_path, base_weights, capsys):
    base_path = write_model(tmp_path, "base", base_weights, "f32")
    ft_path = write_model(tmp_path, "ft", derive.shift_embedding_rows(base_weights, [5, 77]), "q8")
    assert main(["delta", "--base", str(base_path), "--ft", str(ft_path)]) == 0
    out = capsys.readouterr().out
    assert "% of delta energy," in out and "unexplained residual: none" not in out
    assert "  model.embed_tokens.weight: " in out and "2 singular value(s) above the edge" in out
    assert "[embedding_row_outliers] 2 embedding row(s)" in out
    assert "rows: [5, 77]" in out or "rows: [77, 5]" in out  # largest move first
    assert "escalation flags: 2" in out
    assert "not fitted to the remaining residual: lora:" in out


def test_cli_text_names_the_edited_tensor(tmp_path, base_weights, capsys):
    base_path = write_model(tmp_path, "base", base_weights, "f32")
    ft_path = write_model(tmp_path, "ft", derive.rank1_edit(base_weights, 1, scale=0.05), "q8")
    assert main(["delta", "--base", str(base_path), "--ft", str(ft_path)]) == 0
    out = capsys.readouterr().out
    assert "       model.layers.1.mlp.down_proj.weight: singular value " in out
    assert " (0.0499" in out and " of the base norm, " in out  # 5 % of |W| as built, seen through Q8_0
    assert "[localised_edit] localised rank-1 change in 1 MLP matrix(es): model.layers.1.mlp.down_proj.weight" in out


def test_cli_unreadable_input(tmp_path, capsys):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF" + b"\x00" * 3)
    assert main(["delta", "--base", str(bad), "--ft", str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("ftscan delta: cannot read input:")


def test_format_helpers(analyze, base_weights):
    report = analyze(base_weights, ft="f32")
    table = format_table(report)
    assert table[1].split() == ["0"] + ["0"] * 8
    text = format_text(report)
    assert "recipe stack: identical" in text and "24 bit-identical" in text
    np.testing.assert_equal(report.flags, [])

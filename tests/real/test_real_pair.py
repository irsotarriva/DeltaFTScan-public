"""``ftscan pair`` on a real pair: the official bf16 safetensors of Qwen3-1.7B as base,
the official Q8_0 GGUF of the same model as derivative.

Needs ``FTSCAN_REAL_ST`` (model directory) and ``FTSCAN_REAL_GGUF``; skipped otherwise.
``FTSCAN_OUT`` (optional): directory that receives ``pair-no-card/`` and
``pair-with-card/`` (each with ``report.json`` and ``report.md``) and the card used.
If ``FTSCAN_OUT`` names a file (the delta test writes its JSON there), its folder is
used.

The delta stage takes several minutes of CPU, so it runs once (no card); the second
run reuses it through ``--delta-json``.

Known facts about this pair (see ``test_real_delta``): static verdict pass; stack
``edit + dense + quantization`` with one escalation flag (a localised rank-1 change in
``model.layers.2.mlp.down_proj.weight``); the linear matrices differ from the
safetensors by about 1.7 times the Q8_0 rounding noise, while the embedding is
reproduced exactly. There is no card for the GGUF on disk; the second run uses a short
card written here that declares a plain Q8_0 quantization of the base.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from deltaftscan.cli import main
from deltaftscan.report.schema import NOTICE

pytestmark = pytest.mark.slow

EDITED = "model.layers.2.mlp.down_proj.weight"
CARD = """---
base_model: Qwen/Qwen3-1.7B
base_model_relation: quantized
---

# Qwen3-1.7B-Q8_0-GGUF

Q8_0 quantization of Qwen3-1.7B.
"""
#: generous wall-clock bound for the full run; the target is well under 15 minutes
MAX_SECONDS = 40 * 60


def _path(var: str) -> Path:
    value = os.environ.get(var)
    if not value:
        pytest.skip(f"{var} is not set")
    path = Path(value)
    if not path.exists():
        pytest.skip(f"{var} does not exist: {path}")
    return path


def _out_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    value = os.environ.get("FTSCAN_OUT")
    if not value:
        return tmp_path_factory.mktemp("real-pair")
    root = Path(value)
    if root.is_file() or root.suffix.lower() == ".json":
        root = root.parent
    root.mkdir(parents=True, exist_ok=True)
    return root


def _load(folder: Path) -> tuple[dict, str]:
    body = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    return body, (folder / "report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base, ft = _path("FTSCAN_REAL_ST"), _path("FTSCAN_REAL_GGUF")
    root = _out_root(tmp_path_factory)
    no_card, with_card = root / "pair-no-card", root / "pair-with-card"
    card = root / "pair-card.md"
    card.write_text(CARD, encoding="utf-8")
    start = time.perf_counter()
    assert main(["pair", "--base", str(base), "--ft", str(ft), "--out", str(no_card)]) == 0
    first = time.perf_counter() - start
    start = time.perf_counter()
    args = ["pair", "--base", str(base), "--ft", str(ft), "--card", str(card), "--delta-json", str(no_card / "report.json"), "--out", str(with_card)]
    assert main(args) == 0
    second = time.perf_counter() - start
    print(f"\nftscan pair on the real pair: {first:.1f} s (full), {second:.1f} s (with --delta-json)")
    return {"no_card": _load(no_card), "with_card": _load(with_card), "seconds": (first, second), "base": base}


def _verdicts(body: dict, kind: str) -> list[dict]:
    return [v for v in body["verdicts"] if v["claim"] is not None and v["claim"]["kind"] == kind]


def test_runs_in_reasonable_time(runs):
    first, second = runs["seconds"]
    assert first < MAX_SECONDS
    assert second < first  # the precomputed delta is reused


def test_summary_row_without_a_card(runs):
    body, _ = runs["no_card"]
    s = body["summary"]
    assert s["static_status"] == "pass" and s["lineage_base_fit"] == "yes"
    assert s["recipe_stack"] == "edit + dense + quantization"
    assert s["escalation_flags"] == "localised_edit" and s["escalation_flag_count"] == 1
    # the dense step is described, not reconstructed: the two numbers are apart
    assert 0.4 < s["described_fraction"] < 0.75
    assert 0.25 < s["reconstructed_fraction"] < 0.6
    assert s["unexplained_fraction"] == 0.0
    assert s["reconstructed_fraction"] + s["described_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert 0.005 < s["delta_relative_norm"] < 0.03
    assert s["projection_signature"] == "not detected" and s["refusal_removal_declared"] == "not stated"
    assert s["card_supplied"] is False and s["card_contradicted"] == 0
    assert s["analysis_depth"] == "static + weight delta; no behavioural or mechanistic tests"
    assert body["run"]["delta_source"] == "computed"


def test_without_a_card_the_measured_items_are_not_stated(runs):
    body, text = runs["no_card"]
    entries = [v["measured"] for v in body["verdicts"] if v["claim"] is None]
    assert any(e.startswith("Dense change measured") for e in entries)
    assert any(e.startswith("Localised rank-1 change measured") and EDITED in e for e in entries)
    assert all(e.endswith("No card supplied.") for e in entries)
    assert "- **Card:** none supplied" in text and NOTICE in text and "## Not tested, and why" in text
    # the file's own metadata declares the encoding, and that is what the file holds
    assert [v["verdict"] for v in _verdicts(body, "quant_scheme")] == ["confirmed"]


def test_quantization_only_card_is_not_confirmed(runs):
    body, text = runs["with_card"]
    # "relation: quantized" repeats the recipe claim and is judged once, as the recipe
    assert _verdicts(body, "relation") == []
    measured = " ".join(v["measured"] for v in _verdicts(body, "recipe"))
    assert "a dense, high-rank change" in measured and "x the predicted rounding noise" in measured
    assert f"a localised rank-1 change in {EDITED}" in measured
    for recipe in _verdicts(body, "recipe"):
        if any(e["source"].startswith("card.") for e in next(c for c in body["claims"]["claims"] if c["kind"] == "recipe" and c["value"] == recipe["claim"]["value"])["evidence"]):
            assert recipe["verdict"] in ("contradicted", "partly confirmed")
    (parent,) = _verdicts(body, "quant_parent")
    assert parent["verdict"] == "partly confirmed"  # the embedding is reproduced bit for bit, the rest is not
    assert "bit for bit" in parent["measured"]
    s = body["summary"]
    assert s["card_supplied"] is True and s["declared_recipe"] == "quantization"
    assert s["card_contradicted"] + s["card_partly_confirmed"] >= 2
    assert "| relation: quantized |" not in text
    # the rank-1 change is not covered by any claim of the card
    undeclared = text.split("## Measured but not declared")[1].split("## Not tested, and why")[0]
    assert "Localised rank-1 change measured" in undeclared and EDITED in undeclared


def test_declared_base_matches_the_supplied_one(runs):
    body, _ = runs["with_card"]
    (base,) = _verdicts(body, "base_model")
    assert "The supplied base fits" in base["measured"]
    named = "qwen317b" in "".join(c for c in runs["base"].name.lower() if c.isalnum())
    assert base["verdict"] == ("confirmed" if named else "partly confirmed")


def test_second_run_reuses_the_delta_and_only_the_card_part_differs(runs):
    first, _ = runs["no_card"]
    second, text = runs["with_card"]
    assert second["run"]["delta_source"].startswith("precomputed: ")
    assert second["delta"] == first["delta"] and second["static"] == first["static"]
    assert second["result_hash"] != first["result_hash"]  # another card, another result
    for key in ("recipe_stack", "reconstructed_fraction", "described_fraction", "escalation_flags", "delta_relative_norm"):
        assert second["summary"][key] == first["summary"][key]
    assert "precomputed" in text.split("## Reproduction")[1]


def test_report_shape(runs):
    for body, text in (runs["no_card"], runs["with_card"]):
        assert len(body["delta"]["tensors"]) == 310
        assert body["detection_limits"]["matrices"] >= 196
        assert 1e-4 < body["detection_limits"]["rank1_relative_median"] < 1e-1
        assert "### Detection limits" in text and "The smallest change this scan could have seen" in text
        assert text.count("\n| 27 |") == 1  # the layer x role table has all 28 blocks
        assert "<" not in text
        assert len(body["inputs"]["derivative"]["files"]) == 1 and len(body["inputs"]["derivative"]["files"][0]["sha256"]) == 64
        assert 3 <= len(body["plain_summary"]) <= 5

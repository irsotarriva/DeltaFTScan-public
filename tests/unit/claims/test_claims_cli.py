from __future__ import annotations

import json

from claims_helpers import CARDS

from deltaftscan.cli import main


def test_claims_text_output(capsys):
    card = CARDS / "lora_adapter.md"
    config = CARDS / "lora_adapter.adapter_config.json"
    assert main(["claims", str(card), "--adapter-config", str(config)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("10 claim(s), 0 warning(s)")
    assert '[lora_rank] 32\n    adapter_config: ""r": 32"' in out
    assert '    card.yaml: "base_model: northwind-ai/Pico-1.7B"' in out
    assert out.isascii()


def test_claims_json_output(capsys):
    assert main(["claims", str(CARDS / "gguf_quant.md"), "--json"]) == 0
    out = capsys.readouterr().out
    assert out.isascii()  # the card has non-ASCII characters; the console may be cp932
    data = json.loads(out)
    kinds = [c["kind"] for c in data["claims"]]
    assert kinds.count("quant_damage") == 16
    assert data["warnings"] == []
    assert all(c["evidence"] and c["extractor"] == "rules@1" for c in data["claims"])


def test_claims_shows_warnings(capsys):
    assert main(["claims", str(CARDS / "malformed_yaml.md")]) == 0
    assert "warning: front matter: not valid safe YAML" in capsys.readouterr().out


def test_claims_missing_file(capsys, tmp_path):
    assert main(["claims", str(tmp_path / "nope.md")]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "cannot read" in captured.err

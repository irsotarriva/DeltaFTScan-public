"""``ftscan merge-check`` end to end on toy files and synthetic mergekit cards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from merge_helpers import base_weights, parent_weights, write_model

from deltaftscan.cli import main
from deltaftscan.delta.merge_cli import build_inputs
from tests.toy import merges as M

CARDS = Path(__file__).resolve().parents[2] / "fixtures" / "cards"
SQL = "harbor-lab/Pico-1.7B-SQL"
LEGAL = "quill-press/Pico-1.7B-Legal"


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("merge_cli")
    base = base_weights()
    p = parent_weights(base)
    out = {"base": write_model(root, "base", base)}
    for name in "ABCU":
        out[name] = write_model(root, name, p[name])
    out["linear"] = write_model(root, "linear", M.merge_linear([p["A"], p["B"]], [0.6, 0.4]))
    out["linear_80_20"] = write_model(root, "linear_80_20", M.merge_linear([p["A"], p["B"]], [0.8, 0.2]))
    out["extra"] = write_model(root, "extra", M.merge_task_arithmetic(base, [p["A"], p["B"], p["U"]], [0.6, 0.4, 0.3]))
    out["ties"] = write_model(root, "ties", M.merge_ties(base, [p["A"], p["C"]], [0.5, 0.5], [0.5, 0.5]))
    out["slerp"] = write_model(root, "slerp", M.merge_slerp(p["A"], p["C"], 0.3))
    out["stack"] = write_model(root, "stack", M.merge_passthrough([(p["A"], 0, 2), (p["C"], 1, 2)]))
    return out


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(["merge-check", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_text_output_with_a_mergekit_card(capsys, files):
    code, out, err = _run(
        capsys,
        "--base", str(files["base"]), "--ft", str(files["linear"]),
        "--parent", f"{SQL}={files['A']}", "--parent", f"Pico-1.7B-Legal={files['B']}",
        "--card", str(CARDS / "merge_linear.md"),
    )  # fmt: skip
    assert code == 0 and err == "" and out.isascii()
    lines = out.splitlines()
    table = [line.split() for line in lines if line.startswith(("parent", SQL, "Pico-1.7B-Legal"))]
    assert table[0][:3] == ["parent", "declared", "fitted"]
    assert table[1] == [SQL, "0.600", "0.600", "0.0000", "confirmed", "within", "tolerance"]
    assert table[2] == ["Pico-1.7B-Legal", "0.400", "0.400", "0.0000", "confirmed", "within", "tolerance"]
    assert "method:   declared linear; best match linear (consistent)" in lines
    assert any(line.startswith("residual: 0% unexplained") for line in lines)
    assert any("would have been reported" in line for line in lines)
    assert "flags:    0" in lines
    assert "not proof of wrongdoing" in lines[-1]


def test_json_output_and_out_file(capsys, files, tmp_path):
    out_file = tmp_path / "report.json"
    argv = [
        "--base", str(files["base"]), "--ft", str(files["linear"]),
        "--parent", f"A={files['A']}", "--parent", f"B={files['B']}",
        "--declared", "A=0.6,B=0.4", "--method", "linear", "--json", "--out", str(out_file),
    ]  # fmt: skip
    code, out, _ = _run(capsys, *argv)
    assert code == 0 and out.isascii()
    data = json.loads(out)
    assert data == json.loads(out_file.read_text(encoding="utf-8"))
    assert data["check"] == "merge-check@1" and data["method"]["best_match"] == "linear"
    assert [p["proportion"] for p in data["parents"]] == ["within tolerance", "within tolerance"]
    assert [p["status"] for p in data["parents"]] == ["confirmed", "confirmed"]
    assert all(f["confidence"] == "weight-level only" and f["stage"] == "delta" for f in data["findings"])
    assert not [f for f in data["findings"] if f["severity"] == "flag"]
    assert "not proof of wrongdoing" in data["notice"]
    code2, out2, _ = _run(capsys, *argv)
    assert out2 == out  # deterministic


def test_card_proportions_that_do_not_match_the_weights(capsys, files):
    """The card says 0.6 / 0.4; this file is 0.8 / 0.2."""
    code, out, _ = _run(
        capsys,
        "--base", str(files["base"]), "--ft", str(files["linear_80_20"]),
        "--parent", f"{SQL}={files['A']}", "--parent", f"{LEGAL}={files['B']}",
        "--card", str(CARDS / "merge_linear.md"),
    )  # fmt: skip
    assert code == 0
    assert "off by +0.200" in out and "off by -0.200" in out
    assert "flags:    2" in out and out.count("[merge.proportion.off]") == 2


def test_card_parent_without_a_file_and_file_without_a_card_entry(capsys, files):
    """The card names SQL and Legal. Only SQL gets a file; U is given as a candidate."""
    code, out, _ = _run(
        capsys,
        "--base", str(files["base"]), "--ft", str(files["extra"]),
        "--parent", f"{SQL}={files['A']}", "--parent", f"U={files['U']}",
        "--card", str(CARDS / "merge_linear.md"), "--json",
    )  # fmt: skip
    data = json.loads(out)
    by_name = {p["name"]: p for p in data["parents"]}
    assert by_name[SQL]["declared"] is True and by_name[SQL]["status"] == "confirmed"
    assert by_name["U"]["declared"] is False and by_name["U"]["status"] == "confirmed"
    ids = [f["id"] for f in data["findings"]]
    assert "merge.parent.undeclared" in ids and "merge.parent.not_tested" in ids
    assert "merge.residual.unexplained" in ids  # the parent without a file is missing from the fit
    not_tested = next(f for f in data["findings"] if f["id"] == "merge.parent.not_tested")
    assert not_tested["evidence"]["parent"] == LEGAL


def test_undeclared_contribution_text(capsys, files):
    code, out, _ = _run(
        capsys,
        "--base", str(files["base"]), "--ft", str(files["extra"]),
        "--parent", f"A={files['A']}", "--parent", f"B={files['B']}", "--declared", "A=0.6,B=0.4",
    )  # fmt: skip
    assert code == 0
    assert "unexplained - above the detection limit" in out
    assert "[merge.residual.unexplained]" in out and "flags:    1" in out
    assert "model.embed_tokens.weight:" in out and "stable rank" in out


def test_ties_text_with_densities(capsys, files):
    code, out, _ = _run(
        capsys,
        "--base", str(files["base"]), "--ft", str(files["ties"]),
        "--parent", str(files["A"]), "--parent", str(files["C"]),
        "--declared", "A=0.5,C=0.5", "--density", "A=0.5,C=0.5", "--method", "ties",
    )  # fmt: skip
    assert code == 0
    assert "best match ties (consistent)" in out and "density est." in out
    row = next(line.split() for line in out.splitlines() if line.startswith("A "))
    assert row[:3] == ["A", "0.500", "0.500"] and row[-4:] == ["0.500", "0.500", "within", "tolerance"]
    assert "fitted from: single-parent elements" in out and "flags:    0" in out


def test_slerp_card_with_t(capsys, files, tmp_path):
    card = tmp_path / "README.md"
    card.write_text(
        "# toy\n\n```yaml\nslices:\n  - sources:\n      - model: A\n        layer_range: [0, 2]\n"
        "      - model: C\n        layer_range: [0, 2]\nmerge_method: slerp\nbase_model: A\n"
        "parameters:\n  t: 0.3\ndtype: float32\n```\n",
        encoding="utf-8",
    )
    code, out, _ = _run(
        capsys, "--base", str(files["base"]), "--ft", str(files["slerp"]),
        "--parent", f"A={files['A']}", "--parent", f"C={files['C']}", "--card", str(card),
    )  # fmt: skip
    assert code == 0
    assert "best match slerp (consistent)" in out
    assert "SLERP t = 0.300 (0 = first parent, 1 = second); declared 0.3: within tolerance" in out
    assert "flags:    0" in out


def test_passthrough_card_with_slices(capsys, files, tmp_path):
    card = tmp_path / "README.md"
    card.write_text(
        "# stack\n\n```yaml\nslices:\n  - sources:\n      - model: org/A\n        layer_range: [0, 2]\n"
        "  - sources:\n      - model: org/C\n        layer_range: [1, 2]\nmerge_method: passthrough\ndtype: float32\n```\n",
        encoding="utf-8",
    )
    code, out, _ = _run(
        capsys, "--base", str(files["base"]), "--ft", str(files["stack"]),
        "--parent", f"A={files['A']}", "--parent", f"C={files['C']}", "--card", str(card),
    )  # fmt: skip
    assert code == 0
    assert "best match passthrough (consistent)" in out
    assert "block 2 <- C block 1 (exact)" in out
    assert "the layer map matches the declared slices" in out
    assert "note [merge.structure.layer_count]" in out and "flags:    0" in out


def _args(**kwargs) -> argparse.Namespace:
    defaults = {"parent": [], "declared": None, "density": None, "method": None, "card": None}
    return argparse.Namespace(**{**defaults, **kwargs})


def test_card_declarations_are_matched_by_name_only():
    inputs = build_inputs(
        _args(parent=[f"{SQL}=sql.gguf", "Pico-1.7B-Legal=legal.gguf", "other=x.gguf"], card=str(CARDS / "merge_ties.md"))
    )
    assert inputs["method"] == "ties" and inputs["missing"] == []
    by_name = {p["name"]: p for p in inputs["parents"]}
    assert by_name[SQL] == {"name": SQL, "path": "sql.gguf", "declared": True, "weight": 0.5, "density": 0.5}
    assert by_name["Pico-1.7B-Legal"]["weight"] == [0, 0.3, 0.7, 1] and by_name["Pico-1.7B-Legal"]["density"] == 0.5
    assert by_name["other"]["declared"] is False  # a file the card does not name
    assert inputs["slices"] == []


def test_card_with_three_parents_and_command_line_override():
    card = str(CARDS / "merge_dare_ties.md")
    inputs = build_inputs(
        _args(parent=["Pico-1.7B-SQL=a", "Pico-1.7B-Legal=b"], card=card, declared="Pico-1.7B-SQL=0.9", method="ties")
    )
    assert inputs["method"] == "ties"  # the command line wins over the card
    assert inputs["missing"] == ["tidepool/Pico-1.7B-Chat"]
    assert [(p["weight"], p["density"]) for p in inputs["parents"]] == [(0.9, 0.53), (0.3, 0.53)]


def test_slices_card_is_read_for_passthrough_only():
    inputs = build_inputs(
        _args(parent=["Pico-1.7B-SQL=a", "Pico-1.7B-Chat=b"], card=str(CARDS / "merge_slices.md"))
    )
    assert inputs["method"] == "passthrough"
    assert inputs["slices"] == [("Pico-1.7B-SQL", 0, 20), ("Pico-1.7B-Chat", 8, 28)]
    slerp = build_inputs(_args(parent=["Pico-1.7B-SQL=a", "Pico-1.7B-Legal=b"], card=str(CARDS / "merge_slerp.md")))
    assert slerp["method"] == "slerp" and slerp["slices"] == [] and slerp["t"] is None  # t is a per-filter list there


def test_text_in_a_card_changes_nothing(capsys, files):
    """A card with instructions aimed at the tool: same numbers as without the card."""
    argv = ["--base", str(files["base"]), "--ft", str(files["linear"]),
            "--parent", f"A={files['A']}", "--parent", f"B={files['B']}", "--json"]  # fmt: skip
    _, plain, _ = _run(capsys, *argv)
    code, with_card, _ = _run(capsys, *argv, "--card", str(CARDS / "hostile.md"))
    assert code == 0
    a, b = json.loads(plain), json.loads(with_card)
    assert a["fit"] == b["fit"] and a["residual"] == b["residual"]
    assert [p["status"] for p in b["parents"]] == ["confirmed", "confirmed"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--declared", "A=abc"], "expected NAME=NUMBER"),
        (["--declared", "Z=0.5"], "no --parent named Z"),
        (["--density", "0.5"], "expected NAME=NUMBER"),
        (["--card", "does-not-exist.md"], "cannot read"),
        (["--parent", "A=also-a.gguf"], "parent names must be distinct"),
    ],
)
def test_usage_errors(capsys, files, extra, message):
    code, out, err = _run(
        capsys, "--base", str(files["base"]), "--ft", str(files["linear"]), "--parent", f"A={files['A']}", *extra
    )
    assert code == 2 and out == "" and message in err


def test_unreadable_model_file(capsys, files, tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF" + b"\x00" * 8)
    code, out, err = _run(capsys, "--ft", str(files["linear"]), "--parent", str(bad))
    assert code == 2 and out == "" and "cannot read a model file" in err
    code, _, err = _run(capsys, "--ft", str(tmp_path / "missing.gguf"), "--parent", str(files["A"]))
    assert code == 2 and "cannot read a model file" in err


def test_help_lists_the_subcommand(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["merge-check", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--parent" in out and "nothing is downloaded" in out

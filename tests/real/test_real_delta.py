"""Delta stage on a real pair (phase 3 / 4 gate): the official bf16 safetensors of
Qwen3-1.7B as base, the official Q8_0 GGUF of the same model as derivative.

Needs ``FTSCAN_REAL_ST`` (model directory) and ``FTSCAN_REAL_GGUF``; skipped otherwise.
``FTSCAN_OUT`` (optional) receives the full JSON report.

What this pair is, as measured (not what one would assume from the file names):

* the embedding and the norm vectors of the GGUF are the base's values, Q8_0-encoded
  (every block reproduces) or copied;
* the 196 linear matrices are **not** the base's values under Q8_0 rounding: almost no
  block reproduces and the difference is about 1.6 to 1.8 times the predicted Q8_0
  noise (3.9 times in one matrix).

So the expected verdict is not "quantization only", and these tests pin the measured
facts instead of a wished-for label.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from deltaftscan.delta import analyze_delta
from deltaftscan.delta.cli import format_text
from deltaftscan.io import open_source
from deltaftscan.io.source import Role

pytestmark = pytest.mark.slow

EMBED = "model.embed_tokens.weight"
#: generous wall-clock bound; the target on an idle machine is under 10 minutes
MAX_SECONDS = 30 * 60


def _path(var: str) -> Path:
    value = os.environ.get(var)
    if not value:
        pytest.skip(f"{var} is not set")
    path = Path(value)
    if not path.exists():
        pytest.skip(f"{var} does not exist: {path}")
    return path


@pytest.fixture(scope="module")
def report():
    base_path, ft_path = _path("FTSCAN_REAL_ST"), _path("FTSCAN_REAL_GGUF")
    with open_source(base_path) as base, open_source(ft_path) as ft:
        result = analyze_delta(base, ft)
    print(f"\nanalyze_delta on the real pair: {result.seconds:.1f} s")
    print(format_text(result).encode("ascii", "backslashreplace").decode("ascii"))
    out = os.environ.get("FTSCAN_OUT")
    if out:
        # a directory (the pair test writes its reports there) gets delta.json inside
        out = str(Path(out) / "delta.json") if Path(out).is_dir() else out
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result.to_json(), f, indent=2, ensure_ascii=True, allow_nan=False)
            f.write("\n")
    return result


def test_runs_in_reasonable_time_and_writes_valid_json(report):
    assert report.seconds < MAX_SECONDS
    json.dumps(report.to_json(), allow_nan=False)
    assert len(report.tensors) == 310
    # the safetensors store the tied output matrix a second time; the GGUF omits it
    (skipped,) = report.skipped
    assert skipped.name == "lm_head.weight" and skipped.reason == "only_in_base"
    assert "same bytes as model.embed_tokens.weight" in skipped.detail


def test_embedding_is_the_base_under_q8_rounding(report):
    fp = report.tensor(EMBED)
    assert fp.shape == (151936, 2048) and fp.base_dtype == "BF16" and fp.ft_dtype == "Q8_0"
    assert fp.exact.direction == "base->ft" and fp.exact.blocks == 151936 * 2048 // 32
    assert fp.exact.reproduced == fp.exact.blocks  # 100 % of the Q8_0 blocks
    assert fp.noise_ratio == pytest.approx(0.986, abs=0.01)  # measured / predicted noise
    assert fp.n_row_outliers == 0
    # One singular value stands at twice the noise edge although the delta is pure
    # rounding: 1,992 embedding rows are copies of other rows (groups of up to 503
    # identical rows, unused tokens), identical rows get identical rounding errors,
    # and those add up coherently. The exact test settles the tensor regardless.
    assert fp.n_above_edge <= 1 and fp.singular_values[1] < fp.noise.edge
    assert not any(loc["tensor"] == EMBED for loc in report.stack.unexplained_location)


def test_norm_vectors_are_the_same_values(report):
    norms = [fp for fp in report.tensors if fp.role == Role.NORM]
    assert len(norms) == 113
    assert sum(fp.identical == "value" for fp in norms) >= 111
    # two vectors differ in a single element of size 5e-7 (the GGUF holds the float16
    # subnormal next to the base's bf16 value): far below any weight-level meaning
    assert all(fp.rel_norm < 1e-8 for fp in norms)


def test_linear_matrices_are_not_plain_q8_of_the_base(report):
    matrices = [fp for fp in report.tensors if fp.is_matrix and fp.role != Role.EMBED]
    assert len(matrices) == 196
    assert all(fp.exact.share < 0.2 for fp in matrices)  # hardly any block reproduces
    ratios = sorted(fp.noise_ratio for fp in matrices)
    assert 1.5 < ratios[0] and ratios[len(ratios) // 2] == pytest.approx(1.67, abs=0.1) and ratios[-1] < 4.5
    assert all(0.005 < fp.rel_norm < 0.03 for fp in matrices)
    assert all(fp.effective_rank > 0.5 * min(fp.shape) for fp in matrices)  # dense, not low rank


def test_stack_does_not_claim_quantization_only(report):
    stack = report.stack
    names = [s.recipe.name for s in stack.steps]
    assert names != ["quantization"]
    assert "dense" in names and names[-1] == "quantization"
    assert "lora" not in names and "abliteration" not in names
    quant = stack.step("quantization").recipe
    assert quant.fit == "partial"
    assert quant.parameters["exact"]["tensors_reproduced"] == 1  # the embedding
    assert quant.parameters["statistical"]["noise_ratio"] == pytest.approx(1.69, abs=0.1)
    dense = stack.step("dense")
    assert dense.recipe.fit == "yes" and 0.4 < dense.energy_fraction < 0.75
    assert dense.recipe.parameters["layer_share"] == 1.0 and dense.recipe.parameters["role_share"] == 1.0
    assert any(f.id == "delta.quant.not_reproduced" for f in report.findings)
    total = sum(s.energy for s in stack.steps) + stack.unexplained_energy
    assert total == pytest.approx(stack.total_energy, rel=1e-9)


def test_one_neuron_of_layer_2_is_reported_as_a_localised_change(report):
    # mlp_down of layer 2 differs 3.9 times the predicted noise, most of it in one
    # column (the output weights of one MLP neuron): an isolated rank-1 component.
    fp = report.tensor("model.layers.2.mlp.down_proj.weight")
    assert fp.noise_ratio == pytest.approx(3.94, abs=0.1)
    assert fp.singular_values[0] > 10 * fp.singular_values[1]
    edit = report.stack.step("edit")
    assert edit is not None
    assert [e["tensor"] for e in edit.recipe.parameters["edits"]] == ["model.layers.2.mlp.down_proj.weight"]
    assert report.flags == ["localised_edit"]

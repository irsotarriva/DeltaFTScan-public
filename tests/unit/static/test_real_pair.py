"""Stage 1 on the real pair (phase 2 acceptance): official Qwen3-1.7B safetensors
(bf16, the base) against the official Q8_0 GGUF of the same model.

Needs ``FTSCAN_REAL_ST`` (model directory) and ``FTSCAN_REAL_GGUF`` (file); skipped
otherwise.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from deltaftscan.report.schema import Severity
from deltaftscan.static import Stage1Verdict, static_scan
from deltaftscan.static.template import analyze_template, locate_templates
from tests.unit.static.helpers import assert_json_ascii, escalated, ids, one

pytestmark = pytest.mark.slow


def _env_path(name: str, want_dir: bool) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    path = Path(value)
    if not (path.is_dir() if want_dir else path.is_file()):
        pytest.skip(f"{name} does not exist: {path}")
    return path


@pytest.fixture(scope="module")
def real_st() -> Path:
    return _env_path("FTSCAN_REAL_ST", True)


@pytest.fixture(scope="module")
def real_gguf() -> Path:
    return _env_path("FTSCAN_REAL_GGUF", False)


@pytest.fixture(scope="module")
def report(real_st, real_gguf):
    start = time.perf_counter()
    result = static_scan(real_st, real_gguf)
    result.seconds = time.perf_counter() - start
    return result


def test_real_pair_passes(report):
    assert report.verdict is Stage1Verdict.PASS, [(f.id, f.title) for f in report.findings]
    assert escalated(report.findings) == set()
    assert report.seconds < 60, report.seconds


def test_real_pair_findings(report):
    # The differences between the two official files, all expected:
    assert ids(report.findings, Severity.NOTE) == {
        "static.template.changed",  # the two files carry different revisions of the template
        "static.tokenizer.padding_tokens",  # 267 [PAD<id>] rows without a token
        "static.structure.tied_unembedding",  # lm_head.weight stored only in safetensors
        "static.structure.encoding_changed",  # BF16 -> Q8_0 / F32
    }
    assert ids(report.findings, Severity.INFO) <= {"static.inventory.unknown_file", "static.metadata.cross_format"}

    tied = one(report.findings, "static.structure.tied_unembedding")
    assert tied.evidence["side_with_tensor"] == "base"
    assert tied.evidence["byte_identical_to_embedding"] is True
    assert tied.evidence["tensor"]["shape"] == [151936, 2048]

    encoding = one(report.findings, "static.structure.encoding_changed")
    assert encoding.evidence["changes"] == [
        {"base": "BF16", "derivative": "F32", "tensors": 113},
        {"base": "BF16", "derivative": "Q8_0", "tensors": 197},
    ]
    padding = one(report.findings, "static.tokenizer.padding_tokens")
    assert (padding.evidence["first_id"], padding.evidence["last_id"]) == (151669, 151935)
    cross = one(report.findings, "static.metadata.cross_format")
    assert len(cross.evidence["compared"]) == 11

    assert len(report.comparable_tensors) == 310
    assert report.token_changes == []
    assert_json_ascii(report.to_json())


def test_real_pair_inventory(report, real_gguf):
    (gguf,) = report.inventory["derivative"]["files"]
    assert gguf["size"] == real_gguf.stat().st_size and len(gguf["sha256"]) == 64
    kinds = {f["path"]: f["kind"] for f in report.inventory["base"]["files"]}
    assert kinds["model-00001-of-00002.safetensors"] == "weights_safetensors"
    assert kinds["tokenizer.json"] == "tokenizer"
    assert all(f["sha256"] for f in report.inventory["base"]["files"])


def test_real_templates_raise_no_pattern(real_st, real_gguf, opened):
    for path in (real_st, real_gguf):
        (text,) = locate_templates(opened(path)).templates.values()
        analysis = analyze_template(text)
        assert analysis.hits == {} and not analysis.unterminated and analysis.nonprinting == {}

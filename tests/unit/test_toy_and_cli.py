"""Toy model generator, ``open_source`` format detection and ``ftscan inspect``."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from deltaftscan.cli import main
from deltaftscan.io import GGUFSource, SafetensorsSource, detect_format, open_source
from deltaftscan.io.source import ParseError, Role, TensorSource
from tests.toy.models import (
    ToyConfig,
    tensor_shapes,
    toy_tokens,
    toy_weights,
    write_toy_gguf,
    write_toy_safetensors,
)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_toy_shapes():
    shapes = tensor_shapes()
    assert len(shapes) == 24
    assert shapes["model.embed_tokens.weight"] == (512, 64)
    assert shapes["model.layers.1.self_attn.q_proj.weight"] == (64, 64)
    assert shapes["model.layers.1.self_attn.k_proj.weight"] == (32, 64)
    assert shapes["model.layers.1.self_attn.v_proj.weight"] == (32, 64)
    assert shapes["model.layers.1.self_attn.o_proj.weight"] == (64, 64)
    assert shapes["model.layers.1.self_attn.q_norm.weight"] == (16,)
    assert shapes["model.layers.1.mlp.gate_proj.weight"] == (192, 64)
    assert shapes["model.layers.1.mlp.down_proj.weight"] == (64, 192)
    assert "lm_head.weight" not in shapes
    assert tensor_shapes(ToyConfig(tie_embeddings=False))["lm_head.weight"] == (512, 64)
    assert len(set(toy_tokens())) == 512


def test_toy_weights_are_deterministic_and_independent_per_tensor():
    a, b, c = toy_weights(seed=0), toy_weights(seed=0), toy_weights(seed=1)
    assert list(a) == list(b)
    assert all(np.array_equal(a[k], b[k]) and a[k].dtype == np.float32 for k in a)
    assert not np.array_equal(a["model.norm.weight"], c["model.norm.weight"])
    # Removing or adding a tensor does not change the others.
    extra = np.ones((2, 32), dtype=np.float32)
    d = toy_weights(seed=0, overrides={"model.norm.weight": None, "probe.weight": extra})
    assert "model.norm.weight" not in d and np.array_equal(d["probe.weight"], extra)
    assert all(np.array_equal(a[k], d[k]) for k in a if k != "model.norm.weight")
    untied = toy_weights(seed=0, config=ToyConfig(tie_embeddings=False))
    assert all(np.array_equal(a[k], untied[k]) for k in a)


def test_toy_files_are_reproducible(tmp_path):
    g1 = write_toy_gguf(tmp_path / "a.gguf", seed=3)
    g2 = write_toy_gguf(tmp_path / "b.gguf", seed=3)
    assert _sha(g1) == _sha(g2) != _sha(write_toy_gguf(tmp_path / "c.gguf", seed=4))
    s1 = write_toy_safetensors(tmp_path / "s1", seed=3)
    s2 = write_toy_safetensors(tmp_path / "s2", seed=3)
    for name in ("model.safetensors", "config.json", "generation_config.json", "tokenizer_config.json"):
        assert _sha(s1 / name) == _sha(s2 / name)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "Q8_0"])
def test_toy_gguf_dtypes(toy_factory, toy_base_weights, dtype):
    with open_source(toy_factory.gguf("m.gguf", dtype=dtype)) as src:
        assert src.warnings == [] and len(src.metadata) == 28
        assert src.metadata["general.file_type"] == {"F32": 0, "F16": 1, "Q8_0": 7, "BF16": 32}[dtype]
        for t in src.tensors():
            assert t.stored_dtype == (dtype if len(t.shape) > 1 else "F32")
            tol = {"F32": 0.0, "F16": 2.0**-11, "BF16": 2.0**-8, "Q8_0": 0.07}[dtype]
            w = toy_base_weights[t.name]
            assert np.all(np.abs(src.load(t.name) - w) <= tol * np.abs(w).max() + 1e-12), t.name


def test_overrides_build_a_derivative(toy_factory, toy_base_weights):
    name = "model.layers.1.mlp.down_proj.weight"
    rng = np.random.default_rng(0)
    u, v = rng.standard_normal((64, 1)), rng.standard_normal((1, 192))
    changed = (toy_base_weights[name] + 0.01 * (u @ v)).astype(np.float32)
    base = toy_factory.gguf("base.gguf", dtype="F32")
    ft = toy_factory.gguf("ft.gguf", dtype="F32", overrides={name: changed})
    st = toy_factory.safetensors("ft-st", dtype="F32", overrides={name: changed})
    with open_source(base) as b, open_source(ft) as f, open_source(st) as s:
        differing = [t.name for t in b.tensors() if b.sha256(t.name) != f.sha256(t.name)]
        assert differing == [name]
        assert np.array_equal(f.load(name), changed) and np.array_equal(s.load(name), changed)
        delta = f.load(name) - b.load(name)
        assert np.linalg.matrix_rank(delta.astype(np.float64), tol=1e-6) == 1
    # An explicit weight dict is written as given.
    w = toy_weights(seed=7)
    with open_source(toy_factory.gguf("w.gguf", dtype="F32", weights=w)) as src:
        assert all(np.array_equal(src.load(k), v) for k, v in w.items())


def test_untied_toy_has_unembed(toy_factory):
    cfg = ToyConfig(tie_embeddings=False)
    with open_source(toy_factory.gguf("untied.gguf", config=cfg)) as g, open_source(toy_factory.safetensors("untied", config=cfg)) as s:
        for src in (g, s):
            info = src.info("lm_head.weight")
            assert info.role is Role.UNEMBED and info.shape == (512, 64) and src.warnings == []
        assert g.info("lm_head.weight").stored_name == "output.weight"


# ----------------------------------------------------------------------- open_source


def test_open_source_picks_reader(toy_gguf_q8, toy_st_bf16, tmp_path):
    assert detect_format(toy_gguf_q8) == "gguf"
    assert detect_format(toy_st_bf16) == "safetensors"
    assert detect_format(toy_st_bf16 / "model.safetensors") == "safetensors"
    # Detection goes by content, not by file extension.
    renamed = tmp_path / "weights.bin"
    renamed.write_bytes(toy_gguf_q8.read_bytes())
    with open_source(renamed) as src:
        assert isinstance(src, GGUFSource) and isinstance(src, TensorSource)
    renamed.write_bytes((toy_st_bf16 / "model.safetensors").read_bytes())
    with open_source(renamed) as src:
        assert isinstance(src, SafetensorsSource) and src.architecture is None
    with open_source(renamed, architecture="qwen3") as src:
        assert src.info("model.norm.weight").role is Role.NORM
    for junk in (b"", b"GGU", b"hello world, not a model", bytes(64), b"\x80\x04\x95" + bytes(32)):
        renamed.write_bytes(junk)
        with pytest.raises(ParseError) as e:
            open_source(renamed)
        assert e.value.code == "unknown_format"
    (tmp_path / "d").mkdir()
    with pytest.raises(ParseError) as e:
        open_source(tmp_path / "d")
    assert e.value.code == "unknown_format"


def test_all_sources_satisfy_the_protocol(toy_gguf_f16, toy_st_f32, toy_base_weights):
    with open_source(toy_gguf_f16) as g, open_source(toy_st_f32) as s:
        for src in (g, s):
            assert isinstance(src, TensorSource)
            assert isinstance(src.metadata, dict) and isinstance(src.warnings, list)
            name = "model.layers.0.self_attn.o_proj.weight"
            info = src.info(name)
            assert info.writes_residual and not info.is_quantized
            assert src.sha256(name) == hashlib.sha256(src.raw_bytes(name)).hexdigest()
            assert src.parameter_count() == sum(w.size for w in toy_base_weights.values())
        assert np.array_equal(s.load(name), toy_base_weights[name])


# ------------------------------------------------------------------------------- CLI


def test_inspect_text(toy_gguf_q8, toy_st_bf16, capsys):
    assert main(["inspect", str(toy_gguf_q8)]) == 0
    out = capsys.readouterr().out
    assert "format:        gguf" in out and "architecture:  qwen3" in out
    assert "metadata keys: 28" in out
    assert "tensors:       24 (9 F32, 15 Q8_0)" in out
    assert "parameters:    131,456" in out and "warnings:      0" in out
    assert out.isascii()

    assert main(["inspect", str(toy_st_bf16)]) == 0
    out = capsys.readouterr().out
    assert "format:        safetensors" in out and "tensors:       24 (24 BF16)" in out


def test_inspect_json(toy_factory, capsys):
    extra = {"probe.weight": np.ones((2, 32), dtype=np.float32)}
    path = toy_factory.gguf("m.gguf", overrides=extra)
    assert main(["inspect", "--json", str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["format"] == "gguf" and data["architecture"] == "qwen3"
    assert data["kv_count"] == 28 and data["tensor_count"] == 25
    assert data["tensors_by_dtype"] == {"F32": 9, "Q8_0": 16}
    assert data["tensors_by_role"]["other"] == 1
    assert data["parameter_count"] == 131_456 + 64
    assert [w["code"] for w in data["warnings"]] == ["unknown_tensor_name"]


def test_inspect_malformed_file_exits_non_zero_with_one_line(tmp_path, toy_gguf_q8, capsys):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(toy_gguf_q8.read_bytes()[:1000])
    assert main(["inspect", str(bad)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1 and "truncated" in captured.err and "Traceback" not in captured.err
    assert main(["inspect", str(tmp_path / "missing.gguf")]) == 2
    assert "io_error" in capsys.readouterr().err

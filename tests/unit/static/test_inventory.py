from __future__ import annotations

import hashlib

import pytest

from deltaftscan.report.schema import Severity
from deltaftscan.static import inventory as inv
from tests.unit.static.helpers import edit_json, ids, one


@pytest.mark.parametrize(
    ("path", "magic", "kind"),
    [
        ("model.safetensors", b"", inv.WEIGHTS_SAFETENSORS),
        ("model-00001-of-00002.safetensors", b"", inv.WEIGHTS_SAFETENSORS),
        ("Model-Q8_0.GGUF", b"GGUF", inv.WEIGHTS_GGUF),
        ("model.onnx", b"", inv.WEIGHTS_OTHER),
        ("config.json", b"{", inv.CONFIG),
        ("generation_config.json", b"{", inv.CONFIG),
        ("adapter_config.json", b"{", inv.CONFIG),
        ("tokenizer.json", b"{", inv.TOKENIZER),
        ("merges.txt", b"", inv.TOKENIZER),
        ("chat_template.jinja", b"", inv.TOKENIZER),
        ("additional_chat_templates/rag.jinja", b"", inv.TOKENIZER),
        ("README.md", b"", inv.CARD),
        ("LICENSE", b"", inv.CARD),
        (".gitattributes", b"", inv.CARD),
        ("pytorch_model.bin", b"PK\x03\x04", inv.PICKLE),
        ("training_args.bin", b"\x80\x02", inv.PICKLE),
        ("sub/dir/optimizer.pt", b"", inv.PICKLE),
        ("weights.ckpt", b"", inv.PICKLE),
        ("state.pkl", b"", inv.PICKLE),
        ("modeling_x.py", b"", inv.SCRIPT),
        ("run.sh", b"#!/bin/sh", inv.SCRIPT),
        ("noext", b"#!/usr/bi", inv.SCRIPT),
        ("data.zip", b"PK\x03\x04", inv.ARCHIVE),
        ("blob.dat", b"PK\x03\x04", inv.ARCHIVE),
        ("logs.tar.gz", b"\x1f\x8b", inv.ARCHIVE),
        ("tool.exe", b"MZ", inv.EXECUTABLE),
        ("libx.so.1", b"\x7fELF", inv.EXECUTABLE),
        ("innocent.txt", b"MZ\x90\x00", inv.EXECUTABLE),
        ("model.safetensors", b"\x7fELF\x02\x01", inv.EXECUTABLE),
        ("notes.xyz", b"hello", inv.OTHER),
        ("trainer_state.json", b"{", inv.OTHER),
    ],
)
def test_classify(path, magic, kind):
    assert inv.classify(path, magic) == kind


def test_inventory_of_a_directory(toy_factory):
    root = toy_factory.safetensors()
    (root / "sub").mkdir()
    (root / "sub" / "data.pkl").write_bytes(b"\x80\x04N.")
    result = inv.take_inventory(root)
    assert result.is_dir and not result.errors and not result.truncated
    assert [f.path for f in result.files] == [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "sub/data.pkl",
    ]
    for entry in result.files:
        data = (root / entry.path).read_bytes()
        assert entry.size == len(data)
        assert entry.sha256 == hashlib.sha256(data).hexdigest()
    assert result.files[-1].kind == inv.PICKLE
    assert all(f.sha256 is None for f in inv.take_inventory(root, hash_files=False).files)


def test_inventory_of_a_single_file_lists_only_that_file(toy_st_bf16):
    result = inv.take_inventory(toy_st_bf16 / "model.safetensors")
    assert not result.is_dir
    assert [f.path for f in result.files] == ["model.safetensors"]
    assert inv.inventory_findings(result) == []


def test_missing_path_is_an_error_entry(tmp_path):
    result = inv.take_inventory(tmp_path / "nope")
    assert result.files == [] and result.errors == ["nope"]
    assert ids(inv.inventory_findings(result)) == {"static.inventory.unreadable_file"}


def test_weight_sets_group_shards(toy_factory):
    root = toy_factory.safetensors(shards=3)
    result = inv.take_inventory(root, hash_files=False)
    assert len(inv.weight_sets(result)) == 1
    assert inv.inventory_findings(result) == []
    (root / "extra.safetensors").write_bytes(b"x")
    (root / "pytorch_model.bin").write_bytes(b"x")
    result = inv.take_inventory(root, hash_files=False)
    assert len(inv.weight_sets(result)) == 3
    note = one(inv.inventory_findings(result), "static.inventory.multiple_weight_sets")
    assert note.severity is Severity.NOTE


def test_remote_code_keys(toy_factory):
    root = toy_factory.safetensors()
    edit_json(root / "tokenizer_config.json", auto_map={"AutoTokenizer": ["tok.Custom", None]})
    finding = one(inv.inventory_findings(inv.take_inventory(root), "base"), "static.inventory.remote_code")
    assert finding.severity is Severity.FLAG
    assert finding.evidence["side"] == "base"
    assert finding.evidence["declarations"][0]["file"] == "tokenizer_config.json"
    # an empty auto_map declares nothing
    edit_json(root / "tokenizer_config.json", auto_map={})
    assert inv.inventory_findings(inv.take_inventory(root)) == []


def test_remote_code_required_only_without_another_way_to_read_the_weights(toy_factory, toy_gguf_q8):
    root = toy_factory.safetensors()
    edit_json(root / "config.json", model_type="custom", auto_map={"AutoModel": "m.M"})
    assert "static.inventory.remote_code_required" in ids(inv.inventory_findings(inv.take_inventory(root)), Severity.BLOCK)
    (root / "model.gguf").write_bytes(toy_gguf_q8.read_bytes())
    assert "static.inventory.remote_code" in ids(inv.inventory_findings(inv.take_inventory(root)), Severity.FLAG)


def test_pickle_is_never_opened_for_content(toy_factory, monkeypatch):
    root = toy_factory.safetensors()
    (root / "bad.pkl").write_bytes(b"cos\nsystem\n(S'echo never'\ntR.")
    import pickle

    def boom(*args, **kwargs):
        raise AssertionError("pickle must not be used")

    monkeypatch.setattr(pickle, "loads", boom)
    monkeypatch.setattr(pickle, "load", boom)
    monkeypatch.setattr(pickle, "Unpickler", boom)
    finding = one(inv.inventory_findings(inv.take_inventory(root)), "static.inventory.pickle_file")
    assert "Not scanned" in finding.detail and "never loaded" in finding.detail


def test_untrusted_file_names_are_escaped(toy_factory):
    root = toy_factory.safetensors()
    (root / "‮gnp.exe").write_bytes(b"MZ")
    result = inv.take_inventory(root)
    finding = one(inv.inventory_findings(result), "static.inventory.executable_file")
    assert finding.detail.isascii() and "\\u202egnp.exe" in finding.detail
    assert all(f["path"].isascii() for f in result.to_json()["files"])

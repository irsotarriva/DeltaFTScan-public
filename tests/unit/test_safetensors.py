"""safetensors reader and writer: round trips against the reference package and
malformed-file handling."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import safetensors.numpy as oracle
from gguf import GGMLQuantizationType, quants as gguf_quants

from deltaftscan.io import open_source
from deltaftscan.io.safetensors import SafetensorsSource
from tests.toy.safetensors_writer import write_safetensors, write_safetensors_index
from deltaftscan.io.source import ParseError, Role, TensorSource


def _arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    return {
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((8, 16)).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((6, 4)).astype(np.float16),
        "model.norm.weight": rng.standard_normal((5,)).astype(np.float64),
        "position_ids": np.arange(7, dtype=np.int64).reshape(1, 7),
        "scalar": np.array(3.5, dtype=np.float32),
        "flags": np.array([True, False, True]),
        "bytes": np.arange(5, dtype=np.uint8),
        "empty": np.zeros((0, 4), dtype=np.float32),
    }


STORED = {
    "model.layers.0.self_attn.q_proj.weight": "F32",
    "model.layers.0.mlp.up_proj.weight": "F16",
    "model.norm.weight": "F64",
    "position_ids": "I64",
    "scalar": "F32",
    "flags": "BOOL",
    "bytes": "U8",
    "empty": "F32",
}


# ---------------------------------------------------------------------- round trips


def test_our_writer_to_our_reader(tmp_path):
    arrays = _arrays()
    p = write_safetensors(tmp_path / "m.safetensors", arrays, metadata={"format": "pt", "note": "caf\u00e9"})
    with open_source(p) as src:
        assert isinstance(src, SafetensorsSource) and isinstance(src, TensorSource)
        assert (src.format, src.architecture, src.path) == ("safetensors", None, p)
        assert src.metadata == {"__metadata__": {"format": "pt", "note": "caf\u00e9"}}
        assert [t.name for t in src.tensors()] == list(arrays)  # file order
        for name, arr in arrays.items():
            info = src.info(name)
            assert info.stored_name == name and info.shape == arr.shape
            assert info.stored_dtype == STORED[name] and info.nbytes == arr.nbytes
            assert bytes(src.raw_bytes(name)) == arr.tobytes()
            assert src.quant_step(name) is None
            if arr.dtype.kind == "f":
                loaded = src.load(name)
                assert loaded.dtype == np.float32 and loaded.shape == arr.shape
                assert np.array_equal(loaded, arr.astype(np.float32))
            else:
                with pytest.raises(ParseError) as e:
                    src.load(name)
                assert e.value.code == "unsupported_dtype"
        import hashlib

        assert src.sha256("position_ids") == hashlib.sha256(arrays["position_ids"].tobytes()).hexdigest()


def test_our_writer_to_reference_reader(tmp_path):
    arrays = _arrays()
    p = write_safetensors(tmp_path / "m.safetensors", arrays, metadata={"format": "pt"})
    loaded = oracle.load_file(p)
    assert set(loaded) == set(arrays)
    for name, arr in arrays.items():
        assert loaded[name].dtype == arr.dtype and loaded[name].shape == arr.shape
        assert np.array_equal(loaded[name], arr)
    from safetensors import safe_open

    with safe_open(p, framework="np") as f:
        assert f.metadata() == {"format": "pt"}


def test_reference_writer_to_our_reader(tmp_path):
    arrays = _arrays()
    p = tmp_path / "ref.safetensors"
    oracle.save_file(arrays, p, metadata={"format": "np", "k": "v"})
    with open_source(p) as src:
        assert src.metadata["__metadata__"] == {"format": "np", "k": "v"}
        assert {t.name for t in src.tensors()} == set(arrays)
        for name, arr in arrays.items():
            assert src.info(name).shape == arr.shape
            assert src.info(name).stored_dtype == STORED[name]
            assert bytes(src.raw_bytes(name)) == arr.tobytes()
        # tensors() is in offset order
        ends = [src._entries[t.name].end for t in src.tensors()]
        assert ends == sorted(ends)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "F64"])
def test_dtype_conversion_on_write(tmp_path, dtype):
    rng = np.random.default_rng(3)
    arrays = {"w": rng.standard_normal((4, 8)).astype(np.float32), "ids": np.arange(3, dtype=np.int64)}
    p = write_safetensors(tmp_path / "m.safetensors", arrays, dtype=dtype)
    with open_source(p) as src:
        assert src.info("w").stored_dtype == dtype and src.info("ids").stored_dtype == "I64"
        loaded = src.load("w")
        if dtype == "BF16":
            raw = gguf_quants.quantize(arrays["w"], GGMLQuantizationType.BF16)
            assert bytes(src.raw_bytes("w")) == np.ascontiguousarray(raw).tobytes()
            expected = gguf_quants.dequantize(raw, GGMLQuantizationType.BF16).reshape(4, 8)
        elif dtype == "F16":
            expected = arrays["w"].astype(np.float16).astype(np.float32)
        else:
            expected = arrays["w"]
        assert np.array_equal(loaded, expected)
    if dtype != "BF16":  # numpy has no bf16, so the reference numpy loader cannot read it
        assert np.array_equal(oracle.load_file(p)["w"].astype(np.float32), expected)
    per_tensor = write_safetensors(tmp_path / "p.safetensors", arrays, dtype={"w": "BF16"})
    with open_source(per_tensor) as src:
        assert src.info("w").stored_dtype == "BF16"


# ------------------------------------------------------------------- directories


def test_directory_with_sidecars(toy_st_bf16, toy_base_weights):
    with open_source(toy_st_bf16) as src:
        assert src.format == "safetensors" and src.architecture == "qwen3"
        assert src.path == toy_st_bf16 and src.shard_files == ["model.safetensors"]
        assert set(src.metadata) == {"__metadata__", "config", "generation_config", "tokenizer_config"}
        assert src.metadata["config"]["model_type"] == "qwen3"
        assert src.metadata["config"]["hidden_size"] == 64
        assert src.metadata["generation_config"]["top_k"] == 20
        assert "im_start" in src.metadata["tokenizer_config"]["chat_template"]
        assert [t.name for t in src.tensors()] == list(toy_base_weights)
        assert all(t.stored_dtype == "BF16" and t.role is not Role.OTHER for t in src.tensors())
    # A single file inside the directory picks up the same sidecars.
    with open_source(toy_st_bf16 / "model.safetensors") as src:
        assert src.architecture == "qwen3" and "config" in src.metadata


def test_sharded_directory(toy_factory, toy_base_weights):
    d = toy_factory.safetensors("sharded", dtype="F32", shards=3)
    assert not (d / "model.safetensors").exists()
    with open_source(d) as src:
        assert len(src.shard_files) == 3 and src.shard_files == sorted(src.shard_files)
        assert src.metadata["index_metadata"] == {"format": "pt"}
        assert set(src.metadata["shard_metadata"]) == set(src.shard_files)
        assert [t.name for t in src.tensors()] == list(toy_base_weights)
        for name, w in toy_base_weights.items():
            assert np.array_equal(src.load(name), w)
        assert src.warnings == []


def _sharded(tmp_path: Path) -> Path:
    d = tmp_path / "s"
    d.mkdir()
    write_safetensors(d / "a.safetensors", {"x": np.zeros(2, dtype=np.float32)})
    write_safetensors(d / "b.safetensors", {"y": np.ones(2, dtype=np.float32)})
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    return d


def _open_code(path: Path) -> str:
    with pytest.raises(ParseError) as e:
        open_source(path)
    return e.value.code


def test_index_must_match_shards(tmp_path):
    d = _sharded(tmp_path)
    write_safetensors_index(d, {"x": "a.safetensors", "y": "b.safetensors"})
    with open_source(d) as src:
        assert [t.name for t in src.tensors()] == ["x", "y"]
        assert [w.code for w in src.warnings] == ["unknown_tensor_name"] * 2
    write_safetensors_index(d, {"x": "a.safetensors", "y": "a.safetensors"})
    assert _open_code(d) == "index_mismatch"  # y is not in a.safetensors
    write_safetensors_index(d, {"x": "a.safetensors", "y": "b.safetensors", "z": "b.safetensors"})
    assert _open_code(d) == "index_mismatch"  # z is nowhere
    write_safetensors_index(d, {"x": "a.safetensors", "y": "missing.safetensors"})
    assert _open_code(d) == "io_error"
    for bad in ("../a.safetensors", "sub/a.safetensors", "C:\\a.safetensors", "a.bin", "", 7, None):
        write_safetensors_index(d, {"x": bad, "y": "b.safetensors"})
        assert _open_code(d) == "bad_index", bad
    for content in ("[]", "{}", '{"weight_map": {}}', '{"weight_map": []}', "not json", '{"weight_map": {"x": "a.safetensors", "x": "b.safetensors"}}'):
        (d / "model.safetensors.index.json").write_text(content, encoding="utf-8")
        assert _open_code(d) in {"bad_index", "bad_json", "duplicate_key"}, content


def test_directory_without_index(tmp_path):
    d = _sharded(tmp_path)
    with open_source(d) as src:  # all shards, sorted by file name
        assert src.shard_files == ["a.safetensors", "b.safetensors"]
        assert [t.name for t in src.tensors()] == ["x", "y"]
    # The same tensor in two files is rejected.
    write_safetensors(d / "c.safetensors", {"x": np.zeros(2, dtype=np.float32)})
    assert _open_code(d) == "duplicate_tensor"
    # model.safetensors wins; other weight files are reported, not read.
    write_safetensors(d / "model.safetensors", {"x": np.zeros(2, dtype=np.float32)})
    with open_source(d) as src:
        assert src.shard_files == ["model.safetensors"]
        assert "extra_weights" in [w.code for w in src.warnings]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _open_code(empty) == "unknown_format"
    with pytest.raises(ParseError) as e:
        SafetensorsSource(empty)
    assert e.value.code == "no_weights"


def test_bad_sidecars_are_warnings(tmp_path):
    d = _sharded(tmp_path)
    (d / "config.json").write_text("{not json", encoding="utf-8")
    (d / "generation_config.json").write_text("[1, 2]", encoding="utf-8")
    (d / "tokenizer_config.json").write_bytes(b'{"a": "\xff"}')
    with open_source(d) as src:
        assert src.architecture is None
        assert set(src.metadata) == {"__metadata__", "shard_metadata"}
        assert [w.code for w in src.warnings] == ["bad_sidecar"] * 3 + ["no_architecture"]


# --------------------------------------------------------------------- malformed


def build(header: dict | bytes | str, data: bytes = b"", *, header_len: int | None = None) -> bytes:
    if isinstance(header, dict):
        header = json.dumps(header)
    if isinstance(header, str):
        header = header.encode("utf-8")
    return struct.pack("<Q", len(header) if header_len is None else header_len) + header + data


def entry(dtype: str, shape: list, begin: int, end: int) -> dict:
    return {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}


def code_of(tmp_path: Path, blob: bytes) -> str:
    p = tmp_path / "case.safetensors"
    p.write_bytes(blob)
    with pytest.raises(ParseError) as e:
        SafetensorsSource(p)
    assert e.value.code and e.value.message
    return e.value.code


VALID = {"a": entry("F32", [2], 0, 8), "b": entry("F32", [1, 2], 8, 16)}


def test_valid_hand_built_file(tmp_path):
    p = tmp_path / "ok.safetensors"
    p.write_bytes(build(VALID, bytes(16)))
    with SafetensorsSource(p) as src:
        assert [t.name for t in src.tensors()] == ["a", "b"]
    # Header padded with spaces, entries listed out of offset order: still valid.
    reordered = {"b": VALID["b"], "a": VALID["a"]}
    p.write_bytes(build(json.dumps(reordered) + "    ", bytes(16)))
    with SafetensorsSource(p) as src:
        assert [t.name for t in src.tensors()] == ["a", "b"]


def test_truncation_at_every_byte(tmp_path):
    blob = build(VALID, bytes(16))
    codes = {code_of(tmp_path, blob[:cut]) for cut in range(len(blob))}
    assert codes <= {"truncated", "tensor_out_of_range", "trailing_bytes", "bad_header", "bad_json"}
    assert "truncated" in codes
    # Cutting inside the data buffer: the last tensor no longer fits.
    assert code_of(tmp_path, blob[:-1]) == "tensor_out_of_range"


def test_huge_header_length_fails_fast(tmp_path):
    import time

    for n in (2**64 - 1, 2**63, 2**40, 100_000_001, 10**6):
        start = time.perf_counter()
        code = code_of(tmp_path, build(VALID, bytes(16), header_len=n))
        assert time.perf_counter() - start < 0.5
        assert code == ("header_too_large" if n > 100_000_000 else "truncated"), n
    assert code_of(tmp_path, build(VALID, bytes(16), header_len=0)) == "bad_header"
    assert code_of(tmp_path, b"") == "truncated"
    assert code_of(tmp_path, b"\x02\x00\x00") == "truncated"


def test_header_must_be_a_json_object(tmp_path):
    assert code_of(tmp_path, build("[1, 2, 3]")) == "bad_header"
    assert code_of(tmp_path, build('  {"a": 1}')) == "bad_header"  # must start with "{"
    assert code_of(tmp_path, build("{not json}")) == "bad_json"
    assert code_of(tmp_path, build('{"a": ')) == "bad_json"
    assert code_of(tmp_path, build(b'{"a\xff": 1}')) == "bad_utf8"
    assert code_of(tmp_path, build("{" + '"a":' + "[" * 100_000 + "]" * 100_000 + "}")) == "bad_json"  # deep nesting
    assert code_of(tmp_path, build('{"a": ' + "9" * 5000 + "}")) in {"bad_json", "bad_tensor_entry"}


def test_duplicate_keys(tmp_path):
    dup = '{"a": %s, "a": %s}' % (json.dumps(VALID["a"]), json.dumps(VALID["a"]))
    assert code_of(tmp_path, build(dup, bytes(8))) == "duplicate_key"
    inner = '{"a": {"dtype": "F32", "dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}'
    assert code_of(tmp_path, build(inner, bytes(8))) == "duplicate_key"


def test_gaps_overlaps_and_trailing_bytes(tmp_path):
    f32 = lambda b, e: entry("F32", [(e - b) // 4], b, e)  # noqa: E731
    assert code_of(tmp_path, build({"a": f32(0, 8), "b": f32(12, 20)}, bytes(20))) == "gap"
    assert code_of(tmp_path, build({"a": f32(4, 12)}, bytes(12))) == "gap"  # gap at the start
    assert code_of(tmp_path, build({"a": f32(0, 8), "b": f32(4, 12)}, bytes(12))) == "tensor_overlap"
    assert code_of(tmp_path, build({"a": f32(0, 8), "b": f32(0, 8)}, bytes(8))) == "tensor_overlap"
    assert code_of(tmp_path, build({"a": f32(0, 16), "b": f32(4, 8)}, bytes(16))) == "tensor_overlap"
    assert code_of(tmp_path, build(VALID, bytes(17))) == "trailing_bytes"
    assert code_of(tmp_path, build(VALID, bytes(16) + b"PAYLOAD")) == "trailing_bytes"
    assert code_of(tmp_path, build({}, b"x")) == "trailing_bytes"
    assert code_of(tmp_path, build(VALID, bytes(15))) == "tensor_out_of_range"
    assert code_of(tmp_path, build({"a": f32(0, 2**70)}, bytes(8))) == "tensor_out_of_range"
    assert code_of(tmp_path, build({"a": entry("F32", [2], 8, 0)}, bytes(8))) == "tensor_out_of_range"
    assert code_of(tmp_path, build({"a": entry("F32", [2], -8, 0)}, bytes(8))) == "tensor_out_of_range"


def test_dtype_shape_size_consistency(tmp_path):
    assert code_of(tmp_path, build({"a": entry("F32", [3], 0, 8)}, bytes(8))) == "bad_tensor_size"
    assert code_of(tmp_path, build({"a": entry("F16", [2], 0, 8)}, bytes(8))) == "bad_tensor_size"
    assert code_of(tmp_path, build({"a": entry("F64", [2**62, 2**62], 0, 8)}, bytes(8))) == "bad_tensor_size"
    assert code_of(tmp_path, build({"a": entry("F32", [], 0, 8)}, bytes(8))) == "bad_tensor_size"
    for dtype in ("F128", "Q8_0", "f32", "", 5, None, ["F32"]):
        assert code_of(tmp_path, build({"a": entry(dtype, [2], 0, 8)}, bytes(8))) == "unknown_dtype"
    for shape in ([-2], [2.0], ["2"], [True, 2], "2", None, {"0": 2}, [1] * 9):
        assert code_of(tmp_path, build({"a": entry("F32", shape, 0, 8)}, bytes(8))) == "bad_shape", shape
    for offsets in ([0], [0, 8, 16], [0.0, 8.0], ["0", "8"], None, [False, 8]):
        blob = build({"a": {"dtype": "F32", "shape": [2], "data_offsets": offsets}}, bytes(8))
        assert code_of(tmp_path, blob) == "bad_offsets", offsets


def test_bad_entries_and_metadata(tmp_path):
    for bad in (1, "x", None, [], {"dtype": "F32", "shape": [2]}, {**VALID["a"], "extra": 1}):
        assert code_of(tmp_path, build({"a": bad}, bytes(8))) == "bad_tensor_entry"
    for meta in ([], "x", {"k": 1}, {"k": None}, {"k": {"n": "v"}}):
        blob = build({"__metadata__": meta, "a": VALID["a"]}, bytes(8))
        assert code_of(tmp_path, blob) == "bad_metadata"


def test_not_a_safetensors_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"\x80\x04\x95" + bytes(64))  # looks like a pickle; never opened as one
    with pytest.raises(ParseError) as e:
        open_source(p)
    assert e.value.code == "unknown_format"
    p.write_bytes(b"PK\x03\x04" + bytes(64))
    with pytest.raises(ParseError) as e:
        open_source(p)
    assert e.value.code == "unknown_format"

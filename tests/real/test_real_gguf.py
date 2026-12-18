"""Acceptance test of the GGUF reader on a real model file (phase 1 gate).

Needs ``FTSCAN_REAL_GGUF`` pointing at ``Qwen3-1.7B-Q8_0.gguf``; skipped otherwise.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from deltaftscan.io import open_source
from deltaftscan.io.gguf import GGUFSource
from deltaftscan.io.source import Role

pytestmark = pytest.mark.slow

SAMPLED = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.13.mlp.down_proj.weight",
    "model.layers.27.self_attn.k_proj.weight",
    "model.layers.5.self_attn.q_norm.weight",  # F32
)


@pytest.fixture(scope="module")
def real_path() -> Path:
    value = os.environ.get("FTSCAN_REAL_GGUF")
    if not value:
        pytest.skip("FTSCAN_REAL_GGUF is not set")
    path = Path(value)
    if not path.is_file():
        pytest.skip(f"FTSCAN_REAL_GGUF does not exist: {path}")
    return path


@pytest.fixture(scope="module")
def source(real_path):
    start = time.perf_counter()
    src = open_source(real_path)
    src.parse_seconds = time.perf_counter() - start
    yield src
    src.close()


@pytest.fixture(scope="module")
def reference(real_path):
    import gguf

    return gguf.GGUFReader(real_path)


def test_counts_and_architecture(source):
    assert isinstance(source, GGUFSource)
    assert source.format == "gguf" and source.architecture == "qwen3" and source.version == 3
    assert len(source.metadata) == 28
    infos = source.tensors()
    assert len(infos) == 310
    assert Counter(t.stored_dtype for t in infos) == {"Q8_0": 197, "F32": 113}
    assert source.warnings == []
    print(f"\nmetadata parse time: {source.parse_seconds:.3f} s")
    assert source.parse_seconds < 5.0


def test_every_tensor_has_a_role(source):
    infos = source.tensors()
    assert all(t.role is not Role.OTHER for t in infos)
    assert all(t.name != t.stored_name for t in infos)
    roles = Counter(t.role for t in infos)
    assert roles[Role.EMBED] == 1 and Role.UNEMBED not in roles  # tied embedding
    for role in (Role.ATTN_Q, Role.ATTN_K, Role.ATTN_V, Role.ATTN_O, Role.MLP_GATE, Role.MLP_UP, Role.MLP_DOWN):
        assert roles[role] == 28
    assert roles[Role.NORM] == 28 * 4 + 1
    assert sorted({t.layer for t in infos if t.layer is not None}) == list(range(28))
    assert source.info("model.embed_tokens.weight").shape == (151936, 2048)
    assert source.info("model.layers.0.mlp.down_proj.weight").shape == (2048, 6144)
    assert source.info("model.layers.0.self_attn.k_proj.weight").shape == (1024, 2048)


def test_kv_equal_to_gguf_py(source, reference):
    fields = {k: f for k, f in reference.fields.items() if not k.startswith("GGUF.")}
    assert list(source.metadata) == list(fields)
    for key, field in fields.items():
        assert source.metadata[key] == field.contents(), key
        kind = [t.name.lower() for t in field.types]
        expected = f"array[{kind[1]}]" if kind[0] == "array" else kind[0]
        assert source.kv_types[key] == expected, key
    assert len(source.metadata["tokenizer.ggml.tokens"]) == 151936
    assert len(source.metadata["tokenizer.chat_template"]) == 4100


def test_tensor_infos_equal_to_gguf_py(source, reference):
    assert source.data_offset == reference.data_offset
    infos = source.tensors()
    assert [t.stored_name for t in infos] == [t.name for t in reference.tensors]
    for info, ref in zip(infos, reference.tensors):
        assert info.stored_dtype == ref.tensor_type.name, ref.name
        assert list(info.shape) == list(reversed(ref.shape.tolist())), ref.name
        assert info.nbytes == ref.n_bytes, ref.name
        entry = source._entries[info.name]
        assert entry.start == ref.data_offset and entry.end == ref.data_offset + ref.n_bytes, ref.name
    assert source.parameter_count() == sum(int(t.n_elements) for t in reference.tensors)


@pytest.mark.parametrize("name", SAMPLED)
def test_dequantized_values_bit_equal_to_gguf_py(source, reference, name):
    import gguf

    info = source.info(name)
    ref = next(t for t in reference.tensors if t.name == info.stored_name)
    raw = np.asarray(ref.data)
    assert bytes(source.raw_bytes(name)) == raw.tobytes()
    expected = gguf.quants.dequantize(raw, ref.tensor_type).reshape(info.shape)
    got = source.load(name)
    assert got.dtype == np.float32 and got.shape == info.shape
    assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(expected, dtype=np.float32).view(np.uint32))
    step = source.quant_step(name)
    if info.stored_dtype == "Q8_0":
        assert step.shape == info.shape and float(step.min()) >= 0.0
        codes = got / np.where(step == 0, 1, step)
        assert np.array_equal(codes, np.round(codes)) and float(np.abs(codes).max()) <= 127
    else:
        assert step is None


def test_requantizing_dequantized_values_reproduces_the_file(source):
    """Q8_0 is a fixed point of quantize(dequantize(.)) here: the basis of the
    quantization-parent check."""
    from deltaftscan.io import quant

    name = "model.layers.13.mlp.down_proj.weight"
    again = quant.quantize(source.load(name), "Q8_0")
    stored = np.frombuffer(source.raw_bytes(name), dtype=np.uint8)
    same_blocks = np.all(again.reshape(-1, 34) == stored.reshape(-1, 34), axis=1)
    print(f"\nblocks reproduced: {same_blocks.mean():.6f}")
    assert same_blocks.mean() > 0.999

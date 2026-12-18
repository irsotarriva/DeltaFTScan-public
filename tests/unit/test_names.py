"""Canonical name mapping, checked against gguf-py's own tensor map and the toy models."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import MODEL_ARCH, MODEL_ARCH_NAMES
from gguf.tensor_mapping import TensorNameMap

from deltaftscan.io import names, open_source
from deltaftscan.io.source import RESIDUAL_WRITERS, Role
from tests.toy.models import ToyConfig, gguf_name, tensor_shapes

UNTIED = ToyConfig(tie_embeddings=False)
# Q8_0 error per element, in units of the stored block scale d: half a step of rounding,
# plus the f16 rounding of d itself (relative 2**-11) times the largest code (127).
Q8_0_BOUND = 0.5 + 127 * 2.0**-11 + 1e-6


def test_architecture_id_matches_gguf_py():
    assert MODEL_ARCH_NAMES[MODEL_ARCH.QWEN3] == "qwen3"
    assert names.is_known_architecture("qwen3")
    assert not names.is_known_architecture("no-such-arch")
    assert not names.is_known_architecture(None)


def test_qwen3_table_agrees_with_gguf_py_tensor_map():
    oracle = TensorNameMap(MODEL_ARCH.QWEN3, UNTIED.n_layers)
    for hf_name in tensor_shapes(UNTIED):
        expected = oracle.get_name(hf_name, try_suffixes=(".weight", ".bias"))
        assert expected is not None, hf_name
        assert names.to_gguf("qwen3", hf_name) == expected
        back = names.from_gguf("qwen3", expected)
        assert back.known and back.name == hf_name


def test_toy_fixture_names_agree_with_table():
    for hf_name in tensor_shapes(UNTIED):
        assert names.to_gguf("qwen3", hf_name) == gguf_name(hf_name)


@pytest.mark.parametrize(
    ("stored", "canonical", "role", "layer"),
    [
        ("token_embd.weight", "model.embed_tokens.weight", Role.EMBED, None),
        ("output.weight", "lm_head.weight", Role.UNEMBED, None),
        ("output_norm.weight", "model.norm.weight", Role.NORM, None),
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", Role.ATTN_Q, 0),
        ("blk.1.attn_k.weight", "model.layers.1.self_attn.k_proj.weight", Role.ATTN_K, 1),
        ("blk.27.attn_v.weight", "model.layers.27.self_attn.v_proj.weight", Role.ATTN_V, 27),
        ("blk.3.attn_output.weight", "model.layers.3.self_attn.o_proj.weight", Role.ATTN_O, 3),
        ("blk.3.attn_q_norm.weight", "model.layers.3.self_attn.q_norm.weight", Role.NORM, 3),
        ("blk.3.attn_k_norm.weight", "model.layers.3.self_attn.k_norm.weight", Role.NORM, 3),
        ("blk.3.attn_norm.weight", "model.layers.3.input_layernorm.weight", Role.NORM, 3),
        ("blk.3.ffn_norm.weight", "model.layers.3.post_attention_layernorm.weight", Role.NORM, 3),
        ("blk.10.ffn_gate.weight", "model.layers.10.mlp.gate_proj.weight", Role.MLP_GATE, 10),
        ("blk.10.ffn_up.weight", "model.layers.10.mlp.up_proj.weight", Role.MLP_UP, 10),
        ("blk.10.ffn_down.weight", "model.layers.10.mlp.down_proj.weight", Role.MLP_DOWN, 10),
    ],
)
def test_qwen3_mapping_both_directions(stored, canonical, role, layer):
    m = names.from_gguf("qwen3", stored)
    assert (m.name, m.role, m.layer, m.known) == (canonical, role, layer, True)
    h = names.from_hf("qwen3", canonical)
    assert (h.name, h.role, h.layer, h.known) == (canonical, role, layer, True)
    assert names.to_gguf("qwen3", canonical) == stored


def test_residual_writers():
    writers = {
        names.from_gguf("qwen3", n).role
        for n in ("token_embd.weight", "blk.0.attn_output.weight", "blk.0.ffn_down.weight")
    }
    assert writers == set(RESIDUAL_WRITERS)


@pytest.mark.parametrize(
    "stored",
    [
        "blk.0.attn_qq.weight",
        "blk.00.attn_q.weight",  # non-canonical layer index
        "blk.-1.attn_q.weight",
        "blk.1234567.attn_q.weight",  # too many digits
        "blk.0.attn_q.bias",
        "blk.attn_q.weight",
        "rope_freqs.weight",
        "token_embd.weight ",
        "",
    ],
)
def test_unknown_names_keep_stored_name(stored):
    m = names.from_gguf("qwen3", stored)
    assert (m.name, m.role, m.layer, m.known) == (stored, Role.OTHER, None, False)
    assert names.to_gguf("qwen3", stored) is None


def test_unknown_architecture_keeps_stored_name():
    for arch in (None, "llama-unknown"):
        m = names.from_gguf(arch, "blk.0.attn_q.weight")
        assert (m.name, m.role, m.known) == ("blk.0.attn_q.weight", Role.OTHER, False)
        h = names.from_hf(arch, "model.layers.0.self_attn.q_proj.weight")
        assert (h.role, h.known) == (Role.OTHER, False)


# ---------------------------------------------------------------- through the readers


def test_toy_gguf_and_safetensors_have_identical_canonical_view(toy_gguf_q8, toy_st_bf16, toy_base_weights):
    with open_source(toy_gguf_q8) as g, open_source(toy_st_bf16) as s:
        assert g.architecture == s.architecture == "qwen3"
        assert g.warnings == [] and s.warnings == []
        g_infos = {t.name: t for t in g.tensors()}
        s_infos = {t.name: t for t in s.tensors()}
        assert set(g_infos) == set(s_infos) == set(toy_base_weights)
        for name, w in toy_base_weights.items():
            gi, si = g_infos[name], s_infos[name]
            assert gi.shape == si.shape == w.shape, name
            assert (gi.role, gi.layer) == (si.role, si.layer), name
            assert gi.role is not Role.OTHER
            assert si.stored_name == name and gi.stored_name == gguf_name(name)

            gv, sv = g.load(name), s.load(name)
            assert gv.dtype == sv.dtype == np.float32 and gv.shape == sv.shape == w.shape
            # bf16 keeps 8 significant bits: relative error at most 2**-8.
            assert np.all(np.abs(sv - w) <= np.abs(w) * 2.0**-8), name
            if gi.stored_dtype == "Q8_0":
                step = g.quant_step(name)
                assert step.shape == w.shape
                assert np.all(np.abs(gv - w) <= Q8_0_BOUND * step), name
                assert np.all(np.abs(gv - sv) <= Q8_0_BOUND * step + np.abs(w) * 2.0**-8), name
            else:
                assert gi.stored_dtype == "F32" and len(w.shape) == 1
                assert np.array_equal(gv, w)
                assert g.quant_step(name) is None
            assert s.quant_step(name) is None


def test_gguf_dimension_order_is_reversed_on_disk(toy_gguf_f32, toy_base_weights):
    from gguf import GGUFReader

    name = "model.layers.0.mlp.down_proj.weight"
    reader = GGUFReader(toy_gguf_f32)
    stored = {t.name: t for t in reader.tensors}["blk.0.ffn_down.weight"]
    assert stored.shape.tolist() == [192, 64]  # GGUF: in_features first
    del stored, reader
    with open_source(toy_gguf_f32) as g:
        assert g.info(name).shape == (64, 192)  # canonical: (out, in)
        assert np.array_equal(g.load(name), toy_base_weights[name])


def test_roles_and_layers_of_toy_model(toy_gguf_q8):
    with open_source(toy_gguf_q8) as g:
        by_role: dict[Role, int] = {}
        for t in g.tensors():
            by_role[t.role] = by_role.get(t.role, 0) + 1
            assert (t.layer is None) == (t.name in ("model.embed_tokens.weight", "model.norm.weight"))
        assert by_role == {
            Role.EMBED: 1,
            Role.NORM: 9,
            Role.ATTN_Q: 2,
            Role.ATTN_K: 2,
            Role.ATTN_V: 2,
            Role.ATTN_O: 2,
            Role.MLP_GATE: 2,
            Role.MLP_UP: 2,
            Role.MLP_DOWN: 2,
        }


def test_unknown_tensor_and_architecture_give_warnings(toy_factory):
    extra = {"model.layers.0.extra_probe.weight": np.ones((4, 32), dtype=np.float32)}
    p = toy_factory.gguf("extra.gguf", overrides=extra)
    with open_source(p) as g:
        info = g.info("model.layers.0.extra_probe.weight")
        assert info.role is Role.OTHER and info.layer is None
        assert [w.code for w in g.warnings] == ["unknown_tensor_name"]

    from deltaftscan.io.gguf import KV

    p = toy_factory.gguf("arch.gguf", metadata={"general.architecture": KV("mystery", "string")})
    with open_source(p) as g:
        assert g.architecture == "mystery"
        assert [w.code for w in g.warnings] == ["unknown_architecture"]
        assert all(t.role is Role.OTHER and t.name == t.stored_name for t in g.tensors())
    with open_source(p, architecture="qwen3") as g:
        assert g.warnings == [] and g.info("model.norm.weight").role is Role.NORM

    d = toy_factory.safetensors("nocfg", sidecars=False)
    with open_source(d) as s:
        assert s.architecture is None
        assert [w.code for w in s.warnings] == ["no_architecture"]
        assert all(t.role is Role.OTHER for t in s.tensors())

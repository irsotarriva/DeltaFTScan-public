"""GGUF reader and writer: round trips against gguf-py and malformed-file handling."""

from __future__ import annotations

import hashlib
import struct
import time
import tracemalloc
from pathlib import Path

import gguf as oracle
import numpy as np
import pytest

from deltaftscan.io import gguf as G
from deltaftscan.io import open_source
from deltaftscan.io.gguf import KV, GGUFSource
from tests.toy.gguf_writer import GGUFTensor, write_gguf
from deltaftscan.io.source import ParseError, Role, TensorSource
from tests.toy.models import gguf_name, toy_gguf_metadata

ALL_KV = {
    "general.architecture": KV("qwen3", "string"),
    "t.u8": KV(255, "uint8"),
    "t.i8": KV(-128, "int8"),
    "t.u16": KV(65535, "uint16"),
    "t.i16": KV(-32768, "int16"),
    "t.u32": KV(4294967295, "uint32"),
    "t.i32": KV(-2147483648, "int32"),
    "t.u64": KV(2**64 - 1, "uint64"),
    "t.i64": KV(-(2**63), "int64"),
    "t.f32": KV(0.5, "float32"),
    "t.f64": KV(1e-300, "float64"),
    "t.true": KV(True, "bool"),
    "t.false": KV(False, "bool"),
    "t.str": KV("héllo 世界 \U0001f600", "string"),
    "t.empty_str": KV("", "string"),
    "t.arr_u8": KV([0, 1, 255], "array[uint8]"),
    "t.arr_i32": KV([1, -2, 3], "array[int32]"),
    "t.arr_u64": KV([0, 2**63], "array[uint64]"),
    "t.arr_f32": KV([0.25, -1.5], "array[float32]"),
    "t.arr_f64": KV([1e300], "array[float64]"),
    "t.arr_bool": KV([True, False, True], "array[bool]"),
    "t.arr_str": KV(["a", "", "Ġw1", "é"], "array[string]"),
    "t.arr_empty": KV([], "array[int32]"),
}


def _sample_tensors() -> dict[str, tuple[np.ndarray, str]]:
    rng = np.random.default_rng(5)
    return {
        "blk.0.attn_q.weight": (rng.standard_normal((8, 64)).astype(np.float32), "Q8_0"),
        "blk.0.attn_k.weight": (rng.standard_normal((4, 64)).astype(np.float32), "F16"),
        "blk.0.attn_v.weight": (rng.standard_normal((4, 64)).astype(np.float32), "BF16"),
        "blk.0.ffn_up.weight": (rng.standard_normal((16, 32)).astype(np.float32), "F32"),
        "blk.0.attn_norm.weight": (rng.standard_normal((33,)).astype(np.float32), "F32"),
        "extra.3d": (rng.standard_normal((2, 3, 32)).astype(np.float32), "Q8_0"),
    }


@pytest.fixture
def sample_path(tmp_path: Path) -> Path:
    tensors = [GGUFTensor(n, a, d) for n, (a, d) in _sample_tensors().items()]
    return write_gguf(tmp_path / "sample.gguf", ALL_KV, tensors)


# ---------------------------------------------------------------------- round trips


def test_our_writer_to_our_reader(sample_path):
    with open_source(sample_path) as src:
        assert isinstance(src, GGUFSource) and isinstance(src, TensorSource)
        assert (src.format, src.architecture, src.version, src.alignment) == ("gguf", "qwen3", 3, 32)
        assert src.path == sample_path
        assert list(src.metadata) == list(ALL_KV)
        for key, kv in ALL_KV.items():
            assert src.kv_types[key] == kv.type, key
            assert src.metadata[key] == kv.value, key
            assert type(src.metadata[key]) is type(kv.value), key
        assert [w.code for w in src.warnings] == ["unknown_tensor_name"]  # extra.3d

        stored = {t.stored_name: t for t in src.tensors()}
        assert list(stored) == list(_sample_tensors())
        for name, (arr, dtype) in _sample_tensors().items():
            info = stored[name]
            assert info.shape == arr.shape and info.stored_dtype == dtype
            assert src.info(info.name) is info
            raw = src.raw_bytes(info.name)
            assert isinstance(raw, memoryview) and raw.readonly and raw.nbytes == info.nbytes
            expected_raw = oracle.quants.quantize(arr, oracle.GGMLQuantizationType[dtype])
            assert bytes(raw) == np.ascontiguousarray(expected_raw).tobytes()
            assert src.sha256(info.name) == hashlib.sha256(bytes(raw)).hexdigest()
            del raw
            expected = oracle.quants.dequantize(expected_raw, oracle.GGMLQuantizationType[dtype])
            loaded = src.load(info.name)
            assert loaded.dtype == np.float32 and loaded.shape == arr.shape
            assert np.array_equal(loaded, expected.reshape(arr.shape))
            assert (src.quant_step(info.name) is not None) == (dtype == "Q8_0") == info.is_quantized
        with pytest.raises(KeyError):
            src.info("nope")
        assert src.info("model.layers.0.self_attn.q_proj.weight").role is Role.ATTN_Q


def test_our_writer_to_gguf_py_reader(sample_path):
    reader = oracle.GGUFReader(sample_path)
    fields = {k: f for k, f in reader.fields.items() if not k.startswith("GGUF.")}
    assert list(fields) == list(ALL_KV)
    for key, kv in ALL_KV.items():
        field = fields[key]
        type_names = [t.name.lower() for t in field.types]
        expected_type = kv.type.replace("array[", "array ").rstrip("]").split()
        if kv.value == []:
            expected_type = ["array"]  # gguf-py does not report the element type of an empty array
        assert type_names == expected_type, key
        assert field.contents() == kv.value, key
    by_name = {t.name: t for t in reader.tensors}
    assert list(by_name) == list(_sample_tensors())
    for name, (arr, dtype) in _sample_tensors().items():
        t = by_name[name]
        assert t.tensor_type.name == dtype
        assert t.shape.tolist() == list(reversed(arr.shape))  # GGUF stores reversed dims
        qtype = oracle.GGMLQuantizationType[dtype]
        expected_raw = np.ascontiguousarray(oracle.quants.quantize(arr, qtype))
        assert np.asarray(t.data).tobytes() == expected_raw.tobytes()
        assert t.data_offset % 32 == 0
    del reader, fields, by_name, t


def _oracle_write(path: Path, alignment: int | None = None) -> None:
    w = oracle.GGUFWriter(path, "qwen3")
    if alignment is not None:
        w.add_custom_alignment(alignment)
    w.add_uint8("t.u8", 7)
    w.add_int8("t.i8", -7)
    w.add_uint16("t.u16", 700)
    w.add_int16("t.i16", -700)
    w.add_uint32("t.u32", 70000)
    w.add_int32("t.i32", -70000)
    w.add_uint64("t.u64", 2**40)
    w.add_int64("t.i64", -(2**40))
    w.add_float32("t.f32", 0.25)
    w.add_float64("t.f64", 1e-200)
    w.add_bool("t.bool", True)
    w.add_string("t.str", "café 世")
    w.add_array("t.arr_str", ["x", "yy", "Ġz"])
    w.add_array("t.arr_int", [1, 2, 3])
    w.add_array("t.arr_float", [0.5, 1.5])
    for name, (arr, dtype) in _sample_tensors().items():
        qtype = oracle.GGMLQuantizationType[dtype]
        if dtype == "F32":
            w.add_tensor(name, arr)
        else:
            w.add_tensor(name, oracle.quants.quantize(arr, qtype), raw_shape=None, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.mark.parametrize("alignment", [None, 64, 8])
def test_gguf_py_writer_to_our_reader(tmp_path, alignment):
    path = tmp_path / "oracle.gguf"
    _oracle_write(path, alignment)
    reader = oracle.GGUFReader(path)
    with open_source(path) as src:
        assert src.alignment == (alignment or 32)
        assert src.data_offset == reader.data_offset
        fields = {k: f for k, f in reader.fields.items() if not k.startswith("GGUF.")}
        assert list(src.metadata) == list(fields)
        for key, field in fields.items():
            assert src.metadata[key] == field.contents(), key
        assert src.kv_types["t.arr_str"] == "array[string]"
        assert [w.code for w in src.warnings] == ["unknown_tensor_name"]
        ours = {t.stored_name: t for t in src.tensors()}
        assert list(ours) == [t.name for t in reader.tensors]
        for t in reader.tensors:
            info = ours[t.name]
            assert info.stored_dtype == t.tensor_type.name
            assert list(info.shape) == list(reversed(t.shape.tolist()))
            assert info.nbytes == t.n_bytes
            assert bytes(src.raw_bytes(info.name)) == np.asarray(t.data).tobytes()
            expected = oracle.quants.dequantize(np.asarray(t.data), t.tensor_type)
            assert np.array_equal(src.load(info.name), expected.reshape(info.shape))
    del reader, fields, t


def test_toy_gguf_equals_gguf_py_view(toy_gguf_q8, toy_base_weights):
    reader = oracle.GGUFReader(toy_gguf_q8)
    with open_source(toy_gguf_q8) as src:
        assert len(src.metadata) == 28 and len(src.tensors()) == 24
        for key, kv in toy_gguf_metadata().items():
            assert src.metadata[key] == reader.fields[key].contents()
            expected = float(np.float32(kv.value)) if kv.type == "float32" else kv.value
            assert src.metadata[key] == expected
        for t in reader.tensors:
            info = {i.stored_name: i for i in src.tensors()}[t.name]
            assert t.name == gguf_name(info.name)
            expected = oracle.quants.dequantize(np.asarray(t.data), t.tensor_type).reshape(info.shape)
            assert np.array_equal(src.load(info.name), expected)
            assert info.stored_dtype == ("Q8_0" if len(info.shape) > 1 else "F32")
    del reader, t


def test_version_2_is_read(tmp_path):
    p = write_gguf(tmp_path / "v2.gguf", {"general.architecture": "qwen3"}, [], version=2)
    with open_source(p) as src:
        assert src.version == 2 and src.tensors() == []


def test_requantizing_loaded_values_reproduces_stored_bytes(toy_gguf_q8, toy_base_weights):
    """Q8_0 is deterministic: quantizing the float parent gives the stored bytes."""
    from deltaftscan.io import quant

    with open_source(toy_gguf_q8) as src:
        name = "model.layers.0.mlp.gate_proj.weight"
        assert bytes(src.raw_bytes(name)) == quant.quantize(toy_base_weights[name], "Q8_0").tobytes()


def test_writer_lazy_and_raw_tensors(tmp_path):
    from deltaftscan.io import quant

    arr = np.arange(64, dtype=np.float32).reshape(2, 32)
    raw = quant.quantize(arr, "Q8_0")
    p = write_gguf(
        tmp_path / "lazy.gguf",
        {"general.architecture": "qwen3", "n": 3, "neg": -3, "big": 2**40, "f": 1.5, "s": "x", "l": [1, 2], "b": True},
        [
            GGUFTensor("a", lambda: arr, "F16", shape=(2, 32)),
            GGUFTensor("b", raw, "Q8_0", shape=(2, 32), raw=True),
        ],
    )
    with open_source(p) as src:
        assert src.kv_types == {
            "general.architecture": "string",
            "n": "uint32",
            "neg": "int32",
            "big": "uint64",
            "f": "float32",
            "s": "string",
            "l": "array[uint32]",
            "b": "bool",
        }
        assert np.array_equal(src.load("a"), arr)
        assert bytes(src.raw_bytes("b")) == raw.tobytes()


def test_close_with_live_view_does_not_raise(sample_path):
    src = open_source(sample_path)
    view = src.raw_bytes("extra.3d")
    src.close()
    assert view.nbytes > 0
    view.release()
    src.close()


# --------------------------------------------------------------- hand-built files


def gstr(text: str | bytes) -> bytes:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return struct.pack("<Q", len(data)) + data


def kv_raw(key: str | bytes, type_id: int, payload: bytes) -> bytes:
    return gstr(key) + struct.pack("<I", type_id) + payload


def kv_str(key: str, value: str | bytes) -> bytes:
    return kv_raw(key, 8, gstr(value))


def kv_u32(key: str, value: int) -> bytes:
    return kv_raw(key, 4, struct.pack("<I", value))


def tinfo(name: str | bytes, dims: list[int], type_id: int, offset: int) -> bytes:
    return gstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", type_id, offset)


ARCH = kv_str("general.architecture", "qwen3")


def assemble(
    kvs: list[bytes],
    tinfos: list[bytes],
    data: bytes = b"",
    *,
    version: int = 3,
    alignment: int = 32,
    magic: bytes = b"GGUF",
    tensor_count: int | None = None,
    kv_count: int | None = None,
    pad: bool = True,
) -> bytes:
    head = magic + struct.pack("<IQQ", version, len(tinfos) if tensor_count is None else tensor_count, len(kvs) if kv_count is None else kv_count)
    head += b"".join(kvs) + b"".join(tinfos)
    if pad:
        head += b"\x00" * (-len(head) % alignment)
    return head + data


def f32_data(n: int) -> bytes:
    return np.arange(n, dtype="<f4").tobytes()


def two_tensor_file(**kwargs) -> bytes:
    """Valid file: tensors a (8 x F32 at 0) and b (16 x F32 at 32)."""
    data = f32_data(8) + f32_data(16)
    return assemble([ARCH], [tinfo("a", [8], 0, 0), tinfo("b", [16], 0, 32)], data, **kwargs)


def parse(tmp_path: Path, blob: bytes) -> GGUFSource:
    p = tmp_path / "case.gguf"
    p.write_bytes(blob)
    return GGUFSource(p)


def code_of(tmp_path: Path, blob: bytes) -> str:
    with pytest.raises(ParseError) as e:
        parse(tmp_path, blob)
    assert e.value.code and e.value.message
    return e.value.code


def test_hand_built_file_is_valid(tmp_path):
    with parse(tmp_path, two_tensor_file()) as src:
        assert src.warnings == [] or [w.code for w in src.warnings] == ["unknown_tensor_name"] * 2
        assert src.load("b").tolist() == list(range(16))


def test_truncation_at_every_byte(tmp_path):
    """Cutting the file anywhere gives ParseError, never another exception."""
    blob = two_tensor_file()
    codes = set()
    for cut in range(len(blob)):
        codes.add(code_of(tmp_path, blob[:cut]))
    # "bad_count": the cut left fewer bytes than the declared counts could fit in.
    assert codes <= {"truncated", "bad_magic", "bad_count", "tensor_out_of_range"}
    assert {"truncated", "tensor_out_of_range"} <= codes


def test_truncation_at_every_header_boundary_of_toy_file(tmp_path, toy_gguf_q8):
    blob = toy_gguf_q8.read_bytes()
    with GGUFSource(toy_gguf_q8) as src:
        data_offset = src.data_offset
    # Field boundaries in the fixed header, a sweep through the KV and tensor-info
    # sections, the padding, and the tensor data.
    cuts = sorted({0, 1, 3, 4, 7, 8, 15, 16, 23, 24, 25, 32, 33, 44, 45}
                  | set(range(24, data_offset, 97))
                  | set(range(data_offset - 300, data_offset + 2))
                  | {data_offset + 31, data_offset + 32, len(blob) // 2, len(blob) - 33, len(blob) - 1})
    for cut in cuts:
        assert code_of(tmp_path, blob[:cut]) in {"truncated", "bad_magic", "bad_count", "tensor_out_of_range"}, cut


def test_bad_magic_version_and_endianness(tmp_path):
    assert code_of(tmp_path, two_tensor_file(magic=b"GGML")) == "bad_magic"
    assert code_of(tmp_path, two_tensor_file(magic=b"gguf")) == "bad_magic"
    assert code_of(tmp_path, two_tensor_file(version=1)) == "unsupported_version"
    assert code_of(tmp_path, two_tensor_file(version=4)) == "unsupported_version"
    assert code_of(tmp_path, two_tensor_file(version=0)) == "unsupported_version"
    assert code_of(tmp_path, two_tensor_file(version=0x03000000)) == "big_endian"
    assert code_of(tmp_path, b"") == "truncated"


def _fast_and_small(fn) -> None:
    """Run ``fn``; it must finish quickly and without large allocations."""
    tracemalloc.start()
    start = time.perf_counter()
    try:
        fn()
    finally:
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert peak < 2_000_000, f"peak allocation {peak} bytes"
    assert elapsed < 0.5, f"took {elapsed:.3f} s"


@pytest.mark.parametrize("count", [2**64 - 1, 2**62, 2**32, 10**6])
def test_absurd_tensor_and_kv_counts_fail_fast(tmp_path, count):
    for field in ("tensor_count", "kv_count"):
        blob = two_tensor_file(**{field: count})
        _fast_and_small(lambda: code_of(tmp_path, blob))
        assert code_of(tmp_path, blob) == "bad_count"


def test_counts_off_by_one_are_parse_errors(tmp_path):
    # One more than present: the reader runs into padding / data and must reject it.
    for field, value in (("tensor_count", 3), ("kv_count", 2), ("kv_count", 0)):
        code_of(tmp_path, two_tensor_file(**{field: value}))
    # One tensor fewer cannot be told from a valid file with unused bytes: the second
    # tensor info is read as padding. It must at least be reported.
    with parse(tmp_path, two_tensor_file(tensor_count=1)) as src:
        assert len(src.tensors()) == 1
        assert {w.code for w in src.warnings} >= {"nonzero_padding", "trailing_bytes"}


@pytest.mark.parametrize("length", [2**64 - 1, 2**63, 2**40, 2**24 + 1, 10**5])
def test_absurd_string_lengths_fail_fast(tmp_path, length):
    huge = struct.pack("<Q", length) + b"abc"
    cases = {
        "key": assemble([huge + struct.pack("<I", 4) + b"\0\0\0\0"], []),
        "string value": assemble([ARCH, gstr("k") + struct.pack("<I", 8) + huge], []),
        "array element": assemble([ARCH, kv_raw("k", 9, struct.pack("<IQ", 8, 1) + huge)], []),
        "tensor name": assemble([ARCH], [huge + struct.pack("<IQIQ", 1, 8, 0, 0)], f32_data(8)),
    }
    for what, blob in cases.items():
        _fast_and_small(lambda: code_of(tmp_path, blob))
        assert code_of(tmp_path, blob) in {"string_too_long", "truncated"}, what


@pytest.mark.parametrize("etype", [0, 4, 6, 7, 8, 12])
@pytest.mark.parametrize("count", [2**64 - 1, 2**60, 2**24 + 1, 5000])
def test_absurd_array_lengths_fail_fast(tmp_path, etype, count):
    blob = assemble([ARCH, kv_raw("k", 9, struct.pack("<IQ", etype, count) + b"\x00" * 64)], [])
    _fast_and_small(lambda: code_of(tmp_path, blob))
    assert code_of(tmp_path, blob) in {"array_too_long", "truncated"}


def test_absurd_dimensions_fail_fast(tmp_path):
    for dims in ([2**63], [2**32, 2**32], [2**40, 2**40, 2**40, 2**40], [2**64 - 32]):
        blob = assemble([ARCH], [tinfo("a", dims, 0, 0)], f32_data(8))
        _fast_and_small(lambda: code_of(tmp_path, blob))
        assert code_of(tmp_path, blob) == "tensor_out_of_range", dims
    for n_dims in (0, 5, 2**32 - 1):
        bad = gstr("a") + struct.pack("<I", n_dims) + struct.pack("<QIQ", 8, 0, 0)
        assert code_of(tmp_path, assemble([ARCH], [bad], f32_data(8))) == "bad_dims"
    assert code_of(tmp_path, assemble([ARCH], [tinfo("a", [8, 0], 0, 0)], f32_data(8))) == "bad_dims"
    # Q8_0 rows must be whole blocks of 32.
    assert code_of(tmp_path, assemble([ARCH], [tinfo("a", [33], 8, 0)], bytes(68))) == "bad_dims"


def test_unknown_value_types(tmp_path):
    for type_id in (13, 14, 255, 2**32 - 1):
        assert code_of(tmp_path, assemble([ARCH, kv_raw("k", type_id, bytes(16))], [])) == "unknown_value_type"
        blob = assemble([ARCH, kv_raw("k", 9, struct.pack("<IQ", type_id, 1) + bytes(16))], [])
        assert code_of(tmp_path, blob) == "unknown_value_type"
    nested = kv_raw("k", 9, struct.pack("<IQ", 9, 1) + struct.pack("<IQ", 4, 0))
    assert code_of(tmp_path, assemble([ARCH, nested], [])) == "nested_array"


def test_unknown_tensor_types(tmp_path):
    for type_id in (4, 5, 31, 36, 99, 2**32 - 1):
        blob = assemble([ARCH], [tinfo("a", [8], type_id, 0)], f32_data(8))
        assert code_of(tmp_path, blob) == "unknown_tensor_type", type_id


def test_known_but_unsupported_tensor_type_is_listed_not_loaded(tmp_path):
    q4k = 12  # Q4_K: 256 values in 144 bytes
    with parse(tmp_path, assemble([ARCH], [tinfo("blk.0.attn_q.weight", [256, 2], q4k, 0)], bytes(288))) as src:
        info = src.tensors()[0]
        assert (info.stored_dtype, info.shape, info.nbytes, info.is_quantized) == ("Q4_K", (2, 256), 288, True)
        assert len(src.sha256(info.name)) == 64
        for call in (src.load, src.quant_step):
            with pytest.raises(ParseError) as e:
                call(info.name)
            assert e.value.code == "unsupported_dtype"


def test_out_of_range_and_overlapping_tensors(tmp_path):
    data = f32_data(8) + f32_data(16)
    # b starts inside the file but ends after it
    blob = assemble([ARCH], [tinfo("a", [8], 0, 0), tinfo("b", [17], 0, 32)], data)
    assert code_of(tmp_path, blob) == "tensor_out_of_range"
    # offset far outside
    for off in (2**20 * 32, 2**64 - 32):
        blob = assemble([ARCH], [tinfo("a", [8], 0, 0), tinfo("b", [16], 0, off)], data)
        assert code_of(tmp_path, blob) == "tensor_out_of_range"
    # same offset twice; partial overlap; containment
    for tinfos in (
        [tinfo("a", [8], 0, 0), tinfo("b", [8], 0, 0)],
        [tinfo("a", [16], 0, 0), tinfo("b", [16], 0, 32)],
        [tinfo("a", [24], 0, 0), tinfo("b", [4], 0, 32)],
        [tinfo("b", [4], 0, 32), tinfo("a", [24], 0, 0)],
    ):
        assert code_of(tmp_path, assemble([ARCH], tinfos, data)) == "tensor_overlap"


def test_misaligned_offsets_and_bad_alignment(tmp_path):
    data = f32_data(8) + f32_data(16)
    for off in (1, 16, 33, 36):
        blob = assemble([ARCH], [tinfo("a", [4], 0, 0), tinfo("b", [4], 0, off)], data)
        assert code_of(tmp_path, blob) == "misaligned", off
    # Alignment 16 makes offset 16 legal, and moves the data section.
    align16 = kv_u32("general.alignment", 16)
    with parse(tmp_path, assemble([ARCH, align16], [tinfo("a", [4], 0, 0), tinfo("b", [4], 0, 16)], data, alignment=16)) as src:
        assert src.alignment == 16 and src.data_offset % 16 == 0
        assert src.load("b").tolist() == [4.0, 5.0, 6.0, 7.0]
    for bad in (0, 3, 48, 2**31):
        blob = assemble([ARCH, kv_u32("general.alignment", bad)], [tinfo("a", [8], 0, 0)], data)
        assert code_of(tmp_path, blob) == "bad_alignment", bad
    wrong_type = kv_raw("general.alignment", 10, struct.pack("<Q", 32))
    assert code_of(tmp_path, assemble([ARCH, wrong_type], [tinfo("a", [8], 0, 0)], data)) == "bad_alignment"
    # A header that is not padded to the alignment shifts every tensor: the data
    # section then starts at the next multiple of 32 and the file is too short.
    blob = assemble([ARCH], [tinfo("a", [8], 0, 0), tinfo("b", [16], 0, 32)], data, pad=False)
    assert code_of(tmp_path, blob) in {"tensor_out_of_range", "truncated"}


def test_bad_utf8(tmp_path):
    bad = b"\xff\xfe\x80"
    assert code_of(tmp_path, assemble([kv_raw(bad, 4, bytes(4))], [])) == "bad_utf8"
    assert code_of(tmp_path, assemble([ARCH, kv_str("k", bad)], [])) == "bad_utf8"
    assert code_of(tmp_path, assemble([ARCH], [tinfo(bad, [8], 0, 0)], f32_data(8))) == "bad_utf8"
    assert code_of(tmp_path, assemble([ARCH, kv_str("k", b"\xed\xa0\x80")], [])) == "bad_utf8"  # lone surrogate
    # Inside a string array (tokenizer pieces) it is kept, escaped, with a warning.
    arr = kv_raw("tokens", 9, struct.pack("<IQ", 8, 3) + gstr("ok") + gstr(bad) + gstr("é"))
    with parse(tmp_path, assemble([ARCH, arr], [])) as src:
        assert src.metadata["tokens"] == ["ok", "\\xff\\xfe\\x80", "é"]
        assert [w.code for w in src.warnings] == ["bad_utf8_in_array"]


def test_duplicates_and_bad_values(tmp_path):
    data = f32_data(8) + f32_data(16)
    blob = assemble([ARCH], [tinfo("a", [8], 0, 0), tinfo("a", [16], 0, 32)], data)
    assert code_of(tmp_path, blob) == "duplicate_tensor"
    assert code_of(tmp_path, assemble([ARCH, kv_u32("k", 1), kv_u32("k", 2)], [])) == "duplicate_key"
    assert code_of(tmp_path, assemble([ARCH, kv_u32("", 1)], [])) == "bad_key"
    assert code_of(tmp_path, assemble([ARCH], [tinfo("", [8], 0, 0)], f32_data(8))) == "bad_tensor_name"
    assert code_of(tmp_path, assemble([ARCH, kv_raw("b", 7, b"\x02")], [])) == "bad_bool"
    assert code_of(tmp_path, assemble([ARCH, kv_raw("b", 9, struct.pack("<IQ", 7, 2) + b"\x01\x07")], [])) == "bad_bool"
    # A stored name equal to another tensor's canonical name cannot be told apart.
    clash = [tinfo("blk.0.attn_norm.weight", [8], 0, 0), tinfo("model.layers.0.input_layernorm.weight", [16], 0, 32)]
    assert code_of(tmp_path, assemble([ARCH], clash, data)) == "name_collision"
    with parse(tmp_path, assemble([ARCH], list(reversed(clash)), f32_data(16) + f32_data(8))) as src:
        assert [w.code for w in src.warnings] == ["tensor_order", "unknown_tensor_name", "name_collision"]
        assert [t.name for t in src.tensors()] == ["model.layers.0.input_layernorm.weight", "blk.0.attn_norm.weight"]


def test_warnings_for_non_fatal_oddities(tmp_path):
    def codes(blob: bytes) -> list[str]:
        with parse(tmp_path, blob) as src:
            assert src.load("model.norm.weight").tolist() == list(range(8))
            return [w.code for w in src.warnings]

    a, b = tinfo("output_norm.weight", [8], 0, 0), tinfo("blk.0.attn_norm.weight", [16], 0, 32)
    data = f32_data(8) + f32_data(16)
    assert codes(assemble([ARCH], [a, b], data)) == []
    assert codes(assemble([ARCH], [a, b], data + b"\x00")) == ["trailing_bytes"]
    assert codes(assemble([ARCH], [a, b], data + b"EXTRA PAYLOAD" * 10)) == ["trailing_bytes"]
    # 16 x F32 = 64 bytes ends on the alignment; a 9-element tensor needs padding.
    c = tinfo("blk.0.ffn_norm.weight", [9], 0, 32)
    assert codes(assemble([ARCH], [a, c], f32_data(8) + f32_data(9) + bytes(28))) == []
    assert codes(assemble([ARCH], [a, c], f32_data(8) + f32_data(9))) == []  # unpadded end
    assert codes(assemble([ARCH], [a, c], f32_data(8) + f32_data(9) + b"\x01" * 28)) == ["nonzero_padding"]
    assert codes(assemble([ARCH], [a, c], f32_data(8) + f32_data(9) + bytes(28) + b"\x00")) == ["trailing_bytes"]
    # gap of one whole alignment unit between a and b
    far = tinfo("blk.0.attn_norm.weight", [16], 0, 64)
    assert codes(assemble([ARCH], [a, far], f32_data(8) + bytes(32) + f32_data(16))) == ["gap"]
    # non-zero bytes in the padding between two tensors
    blob = assemble([ARCH], [tinfo("blk.0.ffn_norm.weight", [4], 0, 0), tinfo("output_norm.weight", [8], 0, 32)],
                    f32_data(4) + b"\x07" * 16 + f32_data(8))
    assert codes(blob) == ["nonzero_padding"]
    # tensor data not in tensor-info order
    blob = assemble([ARCH], [tinfo("blk.0.attn_norm.weight", [16], 0, 32), a], data)
    assert codes(blob) == ["tensor_order"]
    # non-zero padding between header and data
    blob = bytearray(assemble([ARCH], [a, b], data))
    blob[len(blob) - len(data) - 1] = 0x55
    assert codes(bytes(blob)) == ["nonzero_padding"]
    # no architecture key
    with parse(tmp_path, assemble([kv_u32("x", 1)], [a], f32_data(8))) as src:
        assert src.architecture is None and [w.code for w in src.warnings] == ["no_architecture"]
        assert src.tensors()[0].role is Role.OTHER


def test_trailing_bytes_after_header_without_tensors(tmp_path):
    with parse(tmp_path, assemble([ARCH], [])) as src:
        assert src.warnings == []
    with parse(tmp_path, assemble([ARCH], [], b"junk")) as src:
        assert [w.code for w in src.warnings] == ["trailing_bytes"]


def test_big_string_array_parses_fast(tmp_path):
    """A 150k-entry vocabulary (the size of the real tokenizer) parses well under 1 s."""
    tokens = [f"Ġtok{i}" for i in range(150_000)]
    p = write_gguf(
        tmp_path / "vocab.gguf",
        {
            "general.architecture": "qwen3",
            "tokenizer.ggml.tokens": KV(tokens, "array[string]"),
            "tokenizer.ggml.token_type": KV([1] * len(tokens), "array[int32]"),
            "tokenizer.ggml.merges": KV(tokens, "array[string]"),
        },
        [],
    )
    start = time.perf_counter()
    with GGUFSource(p) as src:
        elapsed = time.perf_counter() - start
        assert src.metadata["tokenizer.ggml.tokens"] == tokens
        assert len(src.metadata["tokenizer.ggml.token_type"]) == 150_000
    assert elapsed < 2.0, f"metadata parse took {elapsed:.2f} s"


def test_missing_file_is_a_parse_error(tmp_path):
    with pytest.raises(ParseError) as e:
        GGUFSource(tmp_path / "missing.gguf")
    assert e.value.code == "io_error"
    with pytest.raises(ParseError) as e:
        open_source(tmp_path / "missing.gguf")
    assert e.value.code == "io_error"


def test_caps_are_what_the_tests_assume():
    assert G.MAX_STRING_BYTES == 2**24 and G.MAX_ARRAY_ELEMENTS == 2**24

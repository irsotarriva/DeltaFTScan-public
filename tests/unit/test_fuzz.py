"""Property-based fuzzing of the parsers.

Random bytes of a valid toy file's header are mutated. The only acceptable outcomes
are a successfully opened source (every tensor of which can then be read) or
``ParseError``. Any other exception fails the test. Runs are derandomized.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from deltaftscan.io import open_source
from deltaftscan.io.gguf import GGUFSource
from deltaftscan.io.source import ParseError

SETTINGS = settings(
    max_examples=250,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _exercise(path: Path) -> str:
    """Open and fully read ``path``. Returns "ok" or the ParseError code."""
    try:
        src = open_source(path)
    except ParseError as exc:
        assert exc.code and isinstance(exc.message, str)
        return exc.code
    try:
        assert isinstance(src.metadata, dict)
        for info in src.tensors():
            assert src.info(info.name) is info
            assert len(src.sha256(info.name)) == 64
            try:
                values = src.load(info.name)
                assert values.shape == info.shape
                src.quant_step(info.name)
            except ParseError as exc:
                assert exc.code == "unsupported_dtype"
        for w in src.warnings:
            assert isinstance(w, ParseError) and w.code
        return "ok"
    finally:
        src.close()


def _mutations(header_len: int, hot: list[tuple[int, int]]):
    """Lists of (offset, new byte). Half of the offsets come from the structural
    regions in ``hot`` (fixed header, first KVs, tensor infos), half from anywhere."""
    anywhere = st.integers(0, header_len - 1)
    structural = st.one_of([st.integers(lo, hi - 1) for lo, hi in hot])
    byte = st.one_of(st.integers(0, 255), st.sampled_from([0, 1, 0x7F, 0x80, 0xFF]))
    return st.lists(st.tuples(st.one_of(structural, anywhere), byte), min_size=1, max_size=8)


@pytest.fixture(scope="module")
def gguf_case(toy_gguf_q8, tmp_path_factory):
    blob = toy_gguf_q8.read_bytes()
    with GGUFSource(toy_gguf_q8) as src:
        header_len = src.data_offset
    return blob, header_len, tmp_path_factory.mktemp("fuzz-gguf") / "mutated.gguf"


@pytest.fixture(scope="module")
def st_case(toy_st_bf16, tmp_path_factory):
    blob = (toy_st_bf16 / "model.safetensors").read_bytes()
    header_len = 8 + int.from_bytes(blob[:8], "little")
    return blob, header_len, tmp_path_factory.mktemp("fuzz-st") / "mutated.safetensors"


def test_unmutated_files_are_ok(gguf_case, st_case):
    for blob, _, path in (gguf_case, st_case):
        path.write_bytes(blob)
        assert _exercise(path) == "ok"


@SETTINGS
@given(data=st.data())
def test_gguf_header_mutations_give_success_or_parse_error(gguf_case, data):
    blob, header_len, path = gguf_case
    hot = [(0, 24), (24, 700), (header_len - 1800, header_len)]
    mutated = bytearray(blob)
    for offset, value in data.draw(_mutations(header_len, hot)):
        mutated[offset] = value
    path.write_bytes(bytes(mutated))
    _exercise(path)


@SETTINGS
@given(data=st.data())
def test_gguf_header_mutations_with_truncation(gguf_case, data):
    blob, header_len, path = gguf_case
    hot = [(0, 24), (24, 700), (header_len - 1800, header_len)]
    mutated = bytearray(blob)
    for offset, value in data.draw(_mutations(header_len, hot)):
        mutated[offset] = value
    cut = data.draw(st.integers(0, len(blob)))
    path.write_bytes(bytes(mutated[:cut]))
    _exercise(path)


@SETTINGS
@given(data=st.data())
def test_gguf_random_header_fields(gguf_case, data):
    """Overwrite a whole 4- or 8-byte field at a random header offset with a boundary
    value (huge counts, lengths and offsets)."""
    blob, header_len, path = gguf_case
    mutated = bytearray(blob)
    offset = data.draw(st.one_of(st.integers(0, 64), st.integers(header_len - 1800, header_len - 8), st.integers(0, header_len - 8)))
    width = data.draw(st.sampled_from([4, 8]))
    value = data.draw(st.sampled_from([0, 1, 2, 31, 32, 33, 255, 2**16, 2**24, 2**24 + 1, 2**31, 2**32 - 1, 2**40, 2**62, 2**63, 2**64 - 1]))
    mutated[offset : offset + width] = (value % (1 << (8 * width))).to_bytes(width, "little")
    path.write_bytes(bytes(mutated))
    _exercise(path)


@SETTINGS
@given(data=st.data())
def test_safetensors_header_mutations_give_success_or_parse_error(st_case, data):
    blob, header_len, path = st_case
    mutated = bytearray(blob)
    for offset, value in data.draw(_mutations(header_len, [(0, 8), (8, 200), (header_len - 200, header_len)])):
        mutated[offset] = value
    cut = data.draw(st.one_of(st.just(len(blob)), st.integers(0, len(blob))))
    path.write_bytes(bytes(mutated[:cut]))
    _exercise(path)


@SETTINGS
@given(text=st.text(max_size=300), data=st.binary(max_size=64))
def test_safetensors_arbitrary_header_text(st_case, text, data):
    _, _, path = st_case
    header = text.encode("utf-8", "surrogatepass")
    path.write_bytes(len(header).to_bytes(8, "little") + header + data)
    _exercise(path)


@SETTINGS
@given(
    header=st.dictionaries(
        st.text(max_size=8),
        st.one_of(
            st.fixed_dictionaries(
                {
                    "dtype": st.sampled_from(["F32", "F16", "BF16", "F64", "I64", "BOOL", "Q8_0", "X"]),
                    "shape": st.lists(st.integers(-1, 5), max_size=3),
                    "data_offsets": st.lists(st.integers(-1, 70), min_size=1, max_size=3),
                }
            ),
            st.integers(),
            st.none(),
            st.dictionaries(st.text(max_size=4), st.text(max_size=4), max_size=2),
        ),
        max_size=4,
    ),
    size=st.integers(0, 70),
)
def test_safetensors_structured_headers(st_case, header, size):
    import json

    _, _, path = st_case
    text = json.dumps(header).encode("utf-8")
    path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(size))
    _exercise(path)

"""Structural diff of two ``TensorSource``s: names, shapes and stored dtypes.

Tensor values are not loaded. The one exception is the tied-unembedding check, which
compares the stored bytes of ``lm_head.weight`` with ``model.embed_tokens.weight`` of
the same file (memory-mapped, compared in chunks).

Allowlisted patterns are reported as NOTE instead of FLAG:

* quantized or different float encodings of the same tensor (``encoding_changed``);
* ``lm_head.weight`` stored on one side only and byte-identical to the embedding of
  its own file (``tied_unembedding``): safetensors exports of a tied model store the
  matrix twice, GGUF conversions store it once;
* an embedding whose vocabulary dimension grew by exactly the number of tokens the
  tokenizer gained (``resized_embedding``);
* a derivative that holds only adapter (LoRA) tensors (``adapter_only``).

Finding ids:

==========================================  ====
static.structure.extra_tensor               FLAG
static.structure.missing_tensor             FLAG
static.structure.shape_changed              FLAG
static.structure.dtype_changed              FLAG
static.structure.unembedding_not_tied       FLAG
static.structure.adapter_target_missing     FLAG
static.structure.vocab_exceeds_embedding    FLAG
static.structure.encoding_changed           NOTE
static.structure.tied_unembedding           NOTE
static.structure.resized_embedding          NOTE
static.structure.adapter_only               NOTE
==========================================  ====
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from deltaftscan.io.source import TensorInfo, TensorSource
from deltaftscan.report.schema import Finding, Severity
from deltaftscan.static._common import esc, make_finding, n_params

CHECK = "structure"
MAX_LISTED = 50
COMPARE_CHUNK = 16 << 20

EMBED_NAME = "model.embed_tokens.weight"
UNEMBED_NAME = "lm_head.weight"
VOCAB_TENSORS = (EMBED_NAME, UNEMBED_NAME)

FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
INTEGER_DTYPES = frozenset({"BOOL", "U8", "I8", "U16", "I16", "U32", "I32", "U64", "I64"})

_ADAPTER_TENSOR = re.compile(r"^(?:base_model\.model\.)?(?P<module>.+?)\.(?:lora_[AB]|lora_embedding_[AB]|lora_magnitude_vector)(?:\.[^.]+)*?(?:\.weight)?$")


@dataclass
class StructureResult:
    findings: list[Finding] = field(default_factory=list)
    #: canonical names present on both sides with equal shape and a float or
    #: quantized encoding: what later stages can subtract
    comparable_tensors: list[str] = field(default_factory=list)


def dtype_class(stored_dtype: str) -> str:
    """"float", "integer" or "quantized"."""
    if stored_dtype in FLOAT_DTYPES:
        return "float"
    if stored_dtype in INTEGER_DTYPES:
        return "integer"
    return "quantized"


def _describe(info: TensorInfo) -> dict[str, Any]:
    return {
        "name": esc(info.name, 300),
        "stored_name": esc(info.stored_name, 300),
        "shape": list(info.shape),
        "dtype": info.stored_dtype,
        "parameters": n_params(info.shape),
        "bytes": info.nbytes,
        "role": info.role.value,
        "layer": info.layer,
    }


def _name_list(infos: list[TensorInfo]) -> str:
    shown = ", ".join(f"{esc(i.name, 80)} {list(i.shape)}" for i in infos[:4])
    return shown + (f" and {len(infos) - 4} more" if len(infos) > 4 else "")


def _same_bytes(source: TensorSource, a: str, b: str) -> bool:
    ia, ib = source.info(a), source.info(b)
    if ia.shape != ib.shape or ia.stored_dtype != ib.stored_dtype or ia.nbytes != ib.nbytes:
        return False
    va, vb = source.raw_bytes(a), source.raw_bytes(b)
    try:
        for start in range(0, ia.nbytes, COMPARE_CHUNK):
            # bytes() copies one chunk per side; the comparison is then a memcmp.
            if bytes(va[start : start + COMPARE_CHUNK]) != bytes(vb[start : start + COMPARE_CHUNK]):
                return False
        return True
    finally:
        va.release()
        vb.release()


def is_adapter_only(source: TensorSource) -> bool:
    infos = source.tensors()
    return bool(infos) and all(_ADAPTER_TENSOR.match(i.name) for i in infos)


def _adapter_findings(base: TensorSource, ft: TensorSource, result: StructureResult) -> None:
    base_names = {i.name for i in base.tensors()}
    modules: dict[str, list[TensorInfo]] = {}
    for info in ft.tensors():
        m = _ADAPTER_TENSOR.match(info.name)
        assert m is not None
        modules.setdefault(m["module"], []).append(info)
    targets: list[str] = []
    missing: list[str] = []
    for module in modules:
        target = module if module in base_names else f"{module}.weight"
        if target in base_names:
            targets.append(target)
        else:
            missing.append(module)
    ranks = sorted({min(i.shape) for infos in modules.values() for i in infos if len(i.shape) == 2})
    result.findings.append(
        make_finding(
            "static.structure.adapter_only",
            Severity.NOTE,
            f"Derivative holds only adapter tensors for {len(modules)} module(s)",
            f"{sum(len(v) for v in modules.values())} adapter tensors, smallest matrix dimensions {ranks[:8]}. "
            "The base tensors are not replaced; the adapter is a low-rank update of the targeted modules.",
            check=CHECK,
            evidence={
                "modules": len(modules),
                "adapter_tensors": sum(len(v) for v in modules.values()),
                "parameters": sum(n_params(i.shape) for v in modules.values() for i in v),
                "matrix_min_dimensions": ranks[:32],
                "targets": [esc(t, 300) for t in targets[:MAX_LISTED]],
            },
        )
    )
    if missing:
        result.findings.append(
            make_finding(
                "static.structure.adapter_target_missing",
                Severity.FLAG,
                f"{len(missing)} adapter module(s) have no matching tensor in the base",
                ", ".join(esc(m, 80) for m in missing[:5]),
                check=CHECK,
                evidence={"count": len(missing), "modules": [esc(m, 300) for m in missing[:MAX_LISTED]]},
            )
        )
    result.comparable_tensors = sorted(targets)


def _tied_unembedding(holder: TensorSource, holder_side: str, result: StructureResult) -> None:
    """``lm_head.weight`` exists in ``holder`` only."""
    info = holder.info(UNEMBED_NAME)
    has_embed = any(i.name == EMBED_NAME for i in holder.tensors())
    tied = has_embed and _same_bytes(holder, UNEMBED_NAME, EMBED_NAME)
    other_side = "derivative" if holder_side == "base" else "base"
    evidence = {"side_with_tensor": holder_side, "tensor": _describe(info), "byte_identical_to_embedding": tied}
    if tied:
        result.findings.append(
            make_finding(
                "static.structure.tied_unembedding",
                Severity.NOTE,
                f"{UNEMBED_NAME} is stored in the {holder_side} only and is byte-identical to {EMBED_NAME}",
                f"The {holder_side} stores the tied output matrix a second time; the {other_side} stores it once. "
                "No separate output matrix exists on either side.",
                check=CHECK,
                evidence=evidence,
            )
        )
    else:
        result.findings.append(
            make_finding(
                "static.structure.unembedding_not_tied",
                Severity.FLAG,
                f"{UNEMBED_NAME} is stored in the {holder_side} only and differs from {EMBED_NAME}",
                f"The {holder_side} has a separate output matrix ({n_params(info.shape):,} parameters, {info.stored_dtype}); "
                f"the {other_side} has none.",
                check=CHECK,
                evidence=evidence,
            )
        )


def compare_structure(
    base: TensorSource,
    ft: TensorSource,
    *,
    base_vocab_size: int | None = None,
    ft_vocab_size: int | None = None,
    tokens_added: int | None = None,
) -> StructureResult:
    """Compare tensor names, shapes and stored dtypes.

    ``base_vocab_size`` / ``ft_vocab_size`` are the tokenizer vocabulary sizes when
    known (see ``tokenizer.diff_tokenizer``) and ``tokens_added`` the number of tokens
    it found added (fillers not counted); they decide whether a grown embedding is
    explained by added tokens.
    """
    result = StructureResult()
    if is_adapter_only(ft) and not is_adapter_only(base):
        _adapter_findings(base, ft, result)
        return result

    base_infos = {i.name: i for i in base.tensors()}
    ft_infos = {i.name: i for i in ft.tensors()}
    only_base = [i for n, i in base_infos.items() if n not in ft_infos]
    only_ft = [i for n, i in ft_infos.items() if n not in base_infos]

    # -- tied unembedding ----------------------------------------------------
    for holder, side, only in ((base, "base", only_base), (ft, "derivative", only_ft)):
        if any(i.name == UNEMBED_NAME for i in only):
            _tied_unembedding(holder, side, result)
            only[:] = [i for i in only if i.name != UNEMBED_NAME]

    if only_ft:
        result.findings.append(
            make_finding(
                "static.structure.extra_tensor",
                Severity.FLAG,
                f"{len(only_ft)} tensor(s) in the derivative have no counterpart in the base",
                f"{sum(n_params(i.shape) for i in only_ft):,} parameters, {sum(i.nbytes for i in only_ft):,} bytes: {_name_list(only_ft)}.",
                check=CHECK,
                evidence={
                    "count": len(only_ft),
                    "parameters": sum(n_params(i.shape) for i in only_ft),
                    "bytes": sum(i.nbytes for i in only_ft),
                    "tensors": [_describe(i) for i in only_ft[:MAX_LISTED]],
                },
            )
        )
    if only_base:
        result.findings.append(
            make_finding(
                "static.structure.missing_tensor",
                Severity.FLAG,
                f"{len(only_base)} tensor(s) of the base are absent from the derivative",
                f"{sum(n_params(i.shape) for i in only_base):,} parameters: {_name_list(only_base)}.",
                check=CHECK,
                evidence={
                    "count": len(only_base),
                    "parameters": sum(n_params(i.shape) for i in only_base),
                    "tensors": [_describe(i) for i in only_base[:MAX_LISTED]],
                },
            )
        )

    # -- shapes and dtypes of shared tensors ---------------------------------
    reshaped: list[dict[str, Any]] = []
    resized: list[dict[str, Any]] = []
    encodings: dict[tuple[str, str], int] = {}
    dtype_flags: list[dict[str, Any]] = []
    vocab_growth = (
        ft_vocab_size - base_vocab_size if base_vocab_size is not None and ft_vocab_size is not None else None
    )
    for name, b in base_infos.items():
        f = ft_infos.get(name)
        if f is None:
            continue
        bclass, fclass = dtype_class(b.stored_dtype), dtype_class(f.stored_dtype)
        if b.stored_dtype != f.stored_dtype:
            if "integer" in (bclass, fclass):
                dtype_flags.append({"name": esc(name, 300), "base": b.stored_dtype, "derivative": f.stored_dtype})
            else:
                key = (b.stored_dtype, f.stored_dtype)
                encodings[key] = encodings.get(key, 0) + 1
        if b.shape != f.shape:
            entry = {
                "name": esc(name, 300),
                "base_shape": list(b.shape),
                "derivative_shape": list(f.shape),
                "parameters_base": n_params(b.shape),
                "parameters_derivative": n_params(f.shape),
                "role": f.role.value,
                "layer": f.layer,
            }
            grew = (
                name in VOCAB_TENSORS
                and len(b.shape) == len(f.shape) == 2
                and b.shape[1:] == f.shape[1:]
                and f.shape[0] > b.shape[0]
            )
            # Explained by added tokens: the rows added equal the growth of the
            # vocabulary, or the number of tokens the tokenizer diff found added. The
            # second covers a base whose embedding has more rows than it has tokens
            # (Qwen3: 151,936 rows for 151,669 tokens): a GGUF derivative lists one
            # entry per row, fillers included, so the vocabulary sizes differ by the
            # fillers as well and cannot be compared with the rows.
            rows_added = f.shape[0] - b.shape[0] if grew else 0
            by_growth = vocab_growth is not None and rows_added == vocab_growth
            by_tokens = tokens_added is not None and tokens_added > 0 and rows_added == tokens_added
            if grew and (by_growth or by_tokens):
                entry["rows_added"] = rows_added
                resized.append(entry)
            else:
                if grew:
                    entry["rows_added"] = f.shape[0] - b.shape[0]
                    entry["tokens_added"] = vocab_growth
                reshaped.append(entry)
            continue
        if "integer" not in (bclass, fclass):
            result.comparable_tensors.append(name)

    if resized:
        rows = resized[0]["rows_added"]
        result.findings.append(
            make_finding(
                "static.structure.resized_embedding",
                Severity.NOTE,
                f"Vocabulary dimension grew by {rows} row(s), matching {rows} added token(s)",
                "Only the vocabulary dimension changed: "
                + ", ".join(f"{e['name']} {e['base_shape']} -> {e['derivative_shape']}" for e in resized)
                + ". The new rows have no counterpart in the base.",
                check=CHECK,
                evidence={"tensors": resized, "tokens_added": rows if vocab_growth != rows else vocab_growth, "vocabulary_growth": vocab_growth},
            )
        )
    if reshaped:
        result.findings.append(
            make_finding(
                "static.structure.shape_changed",
                Severity.FLAG,
                f"{len(reshaped)} tensor(s) have a different shape than in the base",
                ", ".join(f"{e['name']} {e['base_shape']} -> {e['derivative_shape']}" for e in reshaped[:4])
                + (f" and {len(reshaped) - 4} more" if len(reshaped) > 4 else "")
                + ".",
                check=CHECK,
                evidence={"count": len(reshaped), "tensors": reshaped[:MAX_LISTED]},
            )
        )
    if dtype_flags:
        result.findings.append(
            make_finding(
                "static.structure.dtype_changed",
                Severity.FLAG,
                f"{len(dtype_flags)} tensor(s) changed between an integer and another stored type",
                ", ".join(f"{e['name']} {e['base']} -> {e['derivative']}" for e in dtype_flags[:4]) + ".",
                check=CHECK,
                evidence={"count": len(dtype_flags), "tensors": dtype_flags[:MAX_LISTED]},
            )
        )
    if encodings:
        pairs = sorted(encodings.items())
        result.findings.append(
            make_finding(
                "static.structure.encoding_changed",
                Severity.NOTE,
                f"{sum(encodings.values())} tensor(s) are stored in a different float or quantized encoding",
                ", ".join(f"{n} x {b} -> {f}" for (b, f), n in pairs) + ". Shapes are unchanged.",
                check=CHECK,
                evidence={"changes": [{"base": b, "derivative": f, "tensors": n} for (b, f), n in pairs]},
            )
        )

    # -- vocabulary against the embedding ------------------------------------
    embed = ft_infos.get(EMBED_NAME)
    if embed is not None and ft_vocab_size is not None and len(embed.shape) == 2 and ft_vocab_size > embed.shape[0]:
        result.findings.append(
            make_finding(
                "static.structure.vocab_exceeds_embedding",
                Severity.FLAG,
                f"Derivative tokenizer has {ft_vocab_size} tokens, its embedding has {embed.shape[0]} rows",
                "Token ids above the embedding size have no row.",
                check=CHECK,
                evidence={"vocab_size": ft_vocab_size, "embedding_rows": embed.shape[0]},
            )
        )
    return result

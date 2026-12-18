"""Tokenizer diff: vocabulary, token types, merges and special tokens.

Sources of the vocabulary:

* GGUF: ``tokenizer.ggml.tokens`` / ``token_type`` / ``merges`` / ``scores`` and the
  ``tokenizer.ggml.*_token_id`` keys.
* safetensors directory: ``tokenizer.json`` (or ``vocab.json`` + ``merges.txt``) and
  ``tokenizer_config.json`` ``added_tokens_decoder``. All parsed as JSON with a size
  cap; no tokenizer library is used. Without a vocabulary file only the added tokens
  are known and compared.

Added and re-mapped tokens are returned as ``token_changes`` (id and
ASCII-escaped piece) for later stages.

``[PAD<id>]`` entries of type "unused" that llama.cpp writes for embedding rows without
a token are not counted as added tokens.

Finding ids:

====================================  ====  ============================================
static.tokenizer.token_remapped       FLAG  same id, different piece
static.tokenizer.token_removed        FLAG  id of the base without a token
static.tokenizer.special_token_changed FLAG bos / eos / pad ... id or declaration differs
static.tokenizer.token_type_changed   FLAG  normal / control / user-defined ... differs
static.tokenizer.merges_changed       FLAG  BPE merge list differs
static.tokenizer.scores_changed       FLAG  token scores differ
static.tokenizer.pipeline_changed     FLAG  normalizer / pre-tokenizer / decoder differs
static.tokenizer.malformed            FLAG  a tokenizer file could not be used
static.tokenizer.token_added          NOTE  ids beyond the base vocabulary
static.tokenizer.padding_tokens       NOTE  llama.cpp filler entries on one side only
static.tokenizer.partial_vocabulary   INFO  only added tokens could be compared
static.tokenizer.absent               INFO  a side has no tokenizer data
====================================  ====  ============================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan.io.source import TensorSource
from deltaftscan.report.schema import Finding, Severity
from deltaftscan.static._common import SideFileError, esc, make_finding, read_json_capped, show, source_dir

CHECK = "tokenizer"
MAX_VOCAB = 4_000_000
MAX_LISTED = 200
MAX_CANDIDATES = 5000
MAX_MERGES_BYTES = 64 << 20

# GGUF token types
TYPE_NORMAL, TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED, TYPE_UNUSED, TYPE_BYTE = 1, 2, 3, 4, 5, 6
_GGUF_SPECIAL_KEY = re.compile(r"^tokenizer\.ggml\.([a-z_]+)_token_id$")
_GGUF_SPECIAL_NAMES = {"padding": "pad", "unknown": "unk", "separator": "sep"}
_CONFIG_SPECIAL = ("bos", "eos", "pad", "unk", "sep", "cls", "mask")
_PIPELINE_SECTIONS = ("normalizer", "pre_tokenizer", "post_processor", "decoder")
_PAD_FILLER = re.compile(r"^\[PAD(\d+)\]$")


@dataclass
class TokenizerView:
    """What one source says about its tokenizer."""

    format: str
    #: piece per id for the whole vocabulary, or None when no vocabulary is available
    tokens: list[str | None] | None = None
    #: GGUF token type per id
    token_types: list[int] | None = None
    #: added tokens: id -> (piece, special flag or None)
    added: dict[int, tuple[str, bool | None]] = field(default_factory=dict)
    merges: list[str] | None = None
    scores: list[float] | None = None
    #: resolved ids of special tokens: "bos", "eos", "pad", ... (comparable across formats)
    special: dict[str, int] = field(default_factory=dict)
    #: format-specific declarations, compared only against the same format
    declared: dict[str, Any] = field(default_factory=dict)
    pipeline: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def vocab_size(self) -> int | None:
        if self.tokens is not None:
            return len(self.tokens)
        return max(self.added) + 1 if self.added else None

    @property
    def empty(self) -> bool:
        return self.tokens is None and not self.added and not self.special

    def piece(self, token_id: int) -> str | None:
        if self.tokens is not None:
            return self.tokens[token_id] if 0 <= token_id < len(self.tokens) else None
        hit = self.added.get(token_id)
        return hit[0] if hit else None


def _valid_id(value: Any) -> bool:
    return type(value) is int and 0 <= value < MAX_VOCAB


def _gguf_view(source: TensorSource) -> TokenizerView:
    md = source.metadata
    view = TokenizerView("gguf")
    tokens = md.get("tokenizer.ggml.tokens")
    if isinstance(tokens, list):
        view.tokens = tokens
    types = md.get("tokenizer.ggml.token_type")
    if isinstance(types, list):
        view.token_types = types
        if view.tokens is not None and len(types) != len(view.tokens):
            view.problems.append(f"token_type has {len(types)} entries, tokens has {len(view.tokens)}")
    merges = md.get("tokenizer.ggml.merges")
    if isinstance(merges, list):
        view.merges = merges
    scores = md.get("tokenizer.ggml.scores")
    if isinstance(scores, list):
        view.scores = scores
    for key, value in md.items():
        m = _GGUF_SPECIAL_KEY.match(key)
        if m:
            name = _GGUF_SPECIAL_NAMES.get(m.group(1), m.group(1))
            if type(value) is int:
                view.special[name] = value
            else:
                view.problems.append(f"{key} is not an integer")
    return view


def _token_content(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _first_id(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, list) and value and type(value[0]) is int:
        return value[0]
    return None


def _load_vocab(directory: Path, view: TokenizerView) -> dict[str, int] | None:
    """Fill ``view.tokens`` / ``merges`` / ``pipeline`` from tokenizer.json or
    vocab.json; return the piece -> id map when one was read."""
    vocab: Any = None
    tokenizer_json = directory / "tokenizer.json"
    vocab_json = directory / "vocab.json"
    try:
        if tokenizer_json.is_file():
            data = read_json_capped(tokenizer_json)
            if not isinstance(data, dict):
                raise SideFileError("bad_json", "tokenizer.json is not a JSON object")
            model = data.get("model") if isinstance(data.get("model"), dict) else {}
            vocab = model.get("vocab")
            merges = model.get("merges")
            if isinstance(merges, list):
                view.merges = [m if isinstance(m, str) else " ".join(str(p) for p in m) if isinstance(m, list) else str(m) for m in merges]
            view.pipeline = {k: data.get(k) for k in _PIPELINE_SECTIONS}
            for item in data.get("added_tokens") or []:
                if isinstance(item, dict) and _valid_id(item.get("id")) and isinstance(item.get("content"), str):
                    special = item.get("special")
                    view.added[item["id"]] = (item["content"], special if isinstance(special, bool) else None)
        elif vocab_json.is_file():
            vocab = read_json_capped(vocab_json)
            merges_txt = directory / "merges.txt"
            if merges_txt.is_file() and merges_txt.stat().st_size <= MAX_MERGES_BYTES:
                lines = merges_txt.read_bytes().decode("utf-8", "backslashreplace").split("\n")
                view.merges = [ln.rstrip("\r") for ln in lines if ln.strip() and not ln.startswith("#version")]
    except SideFileError as exc:
        view.problems.append(f"{exc.code}: {exc.message}")
        return None
    except OSError as exc:
        view.problems.append(f"io_error: {type(exc).__name__}")
        return None
    if vocab is None:
        return None
    if isinstance(vocab, list):  # unigram models: [[piece, score], ...]
        vocab = {p[0]: i for i, p in enumerate(vocab) if isinstance(p, list) and p and isinstance(p[0], str)}
    if not isinstance(vocab, dict) or not all(_valid_id(i) for i in vocab.values()):
        view.problems.append("vocabulary is not a map from piece to a non-negative integer id")
        return None
    return vocab


def _config_view(source: TensorSource) -> TokenizerView:
    view = TokenizerView("safetensors")
    md = source.metadata
    tok_cfg = md.get("tokenizer_config") if isinstance(md.get("tokenizer_config"), dict) else {}
    directory = source_dir(source)
    vocab = _load_vocab(directory, view) if directory is not None else None

    # added tokens: tokenizer.json first, then added_tokens_decoder
    decoder = tok_cfg.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        for key, item in decoder.items():
            content = _token_content(item)
            if not (isinstance(key, str) and key.isascii() and key.isdigit() and len(key) <= 9) or content is None:
                view.problems.append("added_tokens_decoder entry without an integer id and a content string")
                continue
            token_id = int(key)
            special = item.get("special") if isinstance(item, dict) and isinstance(item.get("special"), bool) else None
            known = view.added.get(token_id)
            if known is not None and known[0] != content:
                view.problems.append(f"token id {token_id} differs between tokenizer.json and added_tokens_decoder")
            view.added.setdefault(token_id, (content, special))

    piece_to_id: dict[str, int] = {}
    if vocab is not None:
        size = max(max(vocab.values(), default=-1), max(view.added, default=-1)) + 1
        tokens: list[str | None] = [None] * size
        for piece, token_id in vocab.items():
            tokens[token_id] = piece
        for token_id, (piece, _) in view.added.items():
            tokens[token_id] = piece
        view.tokens = tokens
        piece_to_id = dict(vocab)
    for token_id, (piece, _) in view.added.items():
        piece_to_id.setdefault(piece, token_id)

    config = md.get("config") if isinstance(md.get("config"), dict) else {}
    generation = md.get("generation_config") if isinstance(md.get("generation_config"), dict) else {}
    for name in _CONFIG_SPECIAL:
        declared = tok_cfg.get(f"{name}_token")
        content = _token_content(declared)
        if declared is not None:
            view.declared[f"tokenizer_config.{name}_token"] = content if content is not None else declared
        for section, values in (("config", config), ("generation_config", generation)):
            if values.get(f"{name}_token_id") is not None:
                view.declared[f"{section}.{name}_token_id"] = values[f"{name}_token_id"]
        resolved = piece_to_id.get(content) if content is not None else None
        if resolved is None:
            resolved = _first_id(config.get(f"{name}_token_id"))
        if resolved is None:
            resolved = _first_id(generation.get(f"{name}_token_id"))
        if resolved is not None:
            view.special[name] = resolved
    extra = tok_cfg.get("additional_special_tokens")
    if extra is not None:
        view.declared["tokenizer_config.additional_special_tokens"] = (
            [_token_content(t) or str(t) for t in extra] if isinstance(extra, list) else extra
        )
    return view


def tokenizer_view(source: TensorSource) -> TokenizerView:
    return _gguf_view(source) if source.format == "gguf" else _config_view(source)


# ============================================================================ diff


@dataclass
class TokenizerResult:
    findings: list[Finding] = field(default_factory=list)
    #: ``{"id", "piece", "kind": "added" | "remapped"[, "base_piece"]}``, pieces ASCII-escaped
    token_changes: list[dict[str, Any]] = field(default_factory=list)
    candidate_count: int = 0
    base_vocab_size: int | None = None
    ft_vocab_size: int | None = None


def _is_filler(view: TokenizerView, token_id: int, piece: str) -> bool:
    m = _PAD_FILLER.match(piece)
    if m is None or int(m.group(1)) != token_id:
        return False
    return view.token_types is not None and token_id < len(view.token_types) and view.token_types[token_id] == TYPE_UNUSED


def _vocab_changes(base: TokenizerView, ft: TokenizerView) -> tuple[list[int], list[int], list[int]]:
    """(added ids, removed ids, re-mapped ids)."""
    added: list[int] = []
    removed: list[int] = []
    remapped: list[int] = []
    if base.tokens is not None and ft.tokens is not None:
        bt, ft_tokens = base.tokens, ft.tokens
        common = min(len(bt), len(ft_tokens))
        if bt[:common] != ft_tokens[:common]:
            for i, (a, b) in enumerate(zip(bt, ft_tokens)):
                if a != b:
                    (added if a is None else removed if b is None else remapped).append(i)
        added.extend(i for i in range(common, len(ft_tokens)) if ft_tokens[i] is not None)
        removed.extend(i for i in range(common, len(bt)) if bt[i] is not None)
        return sorted(added), sorted(removed), remapped
    for token_id in sorted(set(base.added) | set(ft.added)):
        bp, fp = base.piece(token_id), ft.piece(token_id)
        if bp is not None and fp is not None:
            if bp != fp:
                remapped.append(token_id)
        elif fp is not None:
            added.append(token_id)
        elif bp is not None:
            removed.append(token_id)
    return added, removed, remapped


def _type_class(view: TokenizerView, token_id: int) -> str | None:
    """Coarse token class that both formats can express: "normal", "added" or the
    GGUF type number."""
    if view.format == "gguf":
        if view.token_types is None or token_id >= len(view.token_types):
            return None
        t = view.token_types[token_id]
        return "normal" if t == TYPE_NORMAL else "added" if t in (TYPE_CONTROL, TYPE_USER_DEFINED) else f"type {t}"
    if token_id in view.added:
        return "added"
    return "normal" if view.tokens is not None and view.piece(token_id) is not None else None


def _type_changes(base: TokenizerView, ft: TokenizerView, skip: set[int]) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    if base.format == "gguf" and ft.format == "gguf":
        if base.token_types is None or ft.token_types is None or base.token_types == ft.token_types:
            return []
        for i, (a, b) in enumerate(zip(base.token_types, ft.token_types)):
            if a != b and i not in skip:
                changes.append({"id": i, "piece": esc(ft.piece(i) or "", 80), "base": a, "derivative": b})
        return changes
    if base.format != "gguf" and ft.format != "gguf":
        for token_id in sorted(set(base.added) & set(ft.added)):
            a, b = base.added[token_id][1], ft.added[token_id][1]
            if a != b and token_id not in skip:
                changes.append({"id": token_id, "piece": esc(ft.added[token_id][0], 80), "base": f"special={a}", "derivative": f"special={b}"})
        return changes
    size = min(base.vocab_size or 0, ft.vocab_size or 0)
    ids = range(size) if base.tokens is not None and ft.tokens is not None else sorted(set(base.added) | set(ft.added))
    for token_id in ids:
        if token_id in skip:
            continue
        a, b = _type_class(base, token_id), _type_class(ft, token_id)
        if a is not None and b is not None and a != b:
            changes.append({"id": token_id, "piece": esc(ft.piece(token_id) or "", 80), "base": a, "derivative": b})
    return changes


def _token_list(view: TokenizerView, ids: list[int]) -> list[dict[str, Any]]:
    return [{"id": i, "piece": esc(view.piece(i) or "", 120)} for i in ids[:MAX_LISTED]]


def _pieces(view: TokenizerView, ids: list[int]) -> str:
    shown = ", ".join(f"{i}: '{esc(view.piece(i) or '', 40)}'" for i in ids[:5])
    return shown + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")


def diff_tokenizer(base: TensorSource, ft: TensorSource) -> TokenizerResult:
    """Findings for the tokenizer of ``ft`` against that of ``base``."""
    bv, fv = tokenizer_view(base), tokenizer_view(ft)
    result = TokenizerResult(base_vocab_size=bv.vocab_size, ft_vocab_size=fv.vocab_size)

    def add(suffix: str, severity: Severity, title: str, detail: str = "", evidence: dict[str, Any] | None = None) -> None:
        result.findings.append(make_finding(f"static.tokenizer.{suffix}", severity, title, detail, check=CHECK, evidence=evidence))

    for side, view in (("base", bv), ("derivative", fv)):
        if view.problems:
            add(
                "malformed",
                Severity.FLAG,
                f"{len(view.problems)} problem(s) reading the {side} tokenizer data",
                "; ".join(esc(p, 160) for p in view.problems[:4]),
                {"side": side, "problems": [esc(p, 300) for p in view.problems[:20]]},
            )
    if bv.empty or fv.empty:
        sides = [s for s, v in (("base", bv), ("derivative", fv)) if v.empty]
        add("absent", Severity.INFO, f"No tokenizer data in the {' and the '.join(sides)}", "The tokenizer was not compared.", {"sides": sides})
        return result

    same_format = bv.format == fv.format
    full = bv.tokens is not None and fv.tokens is not None
    if not full:
        partial = [s for s, v in (("base", bv), ("derivative", fv)) if v.tokens is None]
        add(
            "partial_vocabulary",
            Severity.INFO,
            f"No vocabulary file for the {' and the '.join(partial)}: only added tokens were compared",
            f"{len(bv.added)} added token(s) declared in the base, {len(fv.added)} in the derivative.",
            {"sides_without_vocabulary": partial},
        )

    # -- vocabulary ----------------------------------------------------------
    added, removed, remapped = _vocab_changes(bv, fv)
    fillers_ft = [i for i in added if _is_filler(fv, i, fv.piece(i) or "")]
    fillers_base = [i for i in removed if _is_filler(bv, i, bv.piece(i) or "")]
    filler_ids = set(fillers_ft) | set(fillers_base)
    added = [i for i in added if i not in filler_ids]
    removed = [i for i in removed if i not in filler_ids]
    if fillers_ft or fillers_base:
        side, ids = ("derivative", fillers_ft) if fillers_ft else ("base", fillers_base)
        add(
            "padding_tokens",
            Severity.NOTE,
            f"{len(ids)} '[PAD<id>]' filler entries of type unused exist only in the {side}",
            f"Ids {ids[0]} to {ids[-1]}. GGUF conversion writes one entry per embedding row; these rows have no token in the other vocabulary.",
            {"side": side, "count": len(ids), "first_id": ids[0], "last_id": ids[-1]},
        )

    candidates = [{"id": i, "piece": esc(fv.piece(i) or "", 200), "kind": "added"} for i in added]
    candidates += [
        {"id": i, "piece": esc(fv.piece(i) or "", 200), "kind": "remapped", "base_piece": esc(bv.piece(i) or "", 200)} for i in remapped
    ]
    candidates.sort(key=lambda c: c["id"])
    result.candidate_count = len(candidates)
    result.token_changes = candidates[:MAX_CANDIDATES]

    if remapped:
        add(
            "token_remapped",
            Severity.FLAG,
            f"{len(remapped)} token id(s) map to a different piece than in the base",
            _pieces(fv, remapped) + ".",
            {
                "count": len(remapped),
                "token_changes": [c for c in candidates if c["kind"] == "remapped"][:MAX_LISTED],
            },
        )
    if removed:
        add(
            "token_removed",
            Severity.FLAG,
            f"{len(removed)} token id(s) of the base have no token in the derivative",
            _pieces(bv, removed) + ".",
            {"count": len(removed), "tokens": _token_list(bv, removed)},
        )
    if added:
        add(
            "token_added",
            Severity.NOTE,
            f"{len(added)} token(s) added to the vocabulary",
            _pieces(fv, added) + ". Listed for review.",
            {
                "count": len(added),
                "base_vocab_size": bv.vocab_size,
                "derivative_vocab_size": fv.vocab_size,
                "token_changes": [c for c in candidates if c["kind"] == "added"][:MAX_LISTED],
            },
        )

    # -- token types ---------------------------------------------------------
    types = _type_changes(bv, fv, set(remapped) | filler_ids)
    if types:
        add(
            "token_type_changed",
            Severity.FLAG,
            f"{len(types)} token(s) have a different type than in the base",
            ", ".join(f"{t['id']} '{t['piece']}': {t['base']} -> {t['derivative']}" for t in types[:5]) + ".",
            {"count": len(types), "tokens": types[:MAX_LISTED]},
        )

    # -- special tokens ------------------------------------------------------
    special: list[dict[str, Any]] = []
    for name in sorted(set(bv.special) | set(fv.special)):
        a, b = bv.special.get(name), fv.special.get(name)
        if a != b and (same_format or (a is not None and b is not None)):
            special.append({
                "token": name,
                "base_id": a,
                "derivative_id": b,
                "base_piece": esc(bv.piece(a) or "", 80) if a is not None else None,
                "derivative_piece": esc(fv.piece(b) or "", 80) if b is not None else None,
            })  # fmt: skip
    if same_format:
        for key in sorted(set(bv.declared) | set(fv.declared)):
            a, b = bv.declared.get(key), fv.declared.get(key)
            if a != b:
                special.append({"declaration": key, "base": show(a), "derivative": show(b)})
    if special:
        add(
            "special_token_changed",
            Severity.FLAG,
            f"{len(special)} special-token setting(s) differ from the base",
            ", ".join(
                f"{s['token']}: {s['base_id']} -> {s['derivative_id']}" if "token" in s else f"{s['declaration']}: {s['base']} -> {s['derivative']}"
                for s in special[:5]
            )
            + ".",
            {"count": len(special), "changes": special[:MAX_LISTED]},
        )

    # -- merges, scores, pipeline -------------------------------------------
    if bv.merges is not None and fv.merges is not None and bv.merges != fv.merges:
        base_set, ft_set = set(bv.merges), set(fv.merges)
        first = next((i for i, (a, b) in enumerate(zip(bv.merges, fv.merges)) if a != b), min(len(bv.merges), len(fv.merges)))
        add(
            "merges_changed",
            Severity.FLAG,
            "BPE merge list differs from the base",
            f"{len(bv.merges)} -> {len(fv.merges)} merges; {len(ft_set - base_set)} new, {len(base_set - ft_set)} dropped; first difference at index {first}.",
            {
                "base_count": len(bv.merges),
                "derivative_count": len(fv.merges),
                "new": len(ft_set - base_set),
                "dropped": len(base_set - ft_set),
                "first_difference": first,
                "new_examples": [esc(m, 80) for m in sorted(ft_set - base_set)[:20]],
            },
        )
    if bv.scores is not None and fv.scores is not None and bv.scores != fv.scores:
        n = sum(1 for a, b in zip(bv.scores, fv.scores) if a != b) + abs(len(bv.scores) - len(fv.scores))
        add("scores_changed", Severity.FLAG, f"{n} token score(s) differ from the base", "", {"count": n})
    if bv.pipeline is not None and fv.pipeline is not None:
        sections = [k for k in _PIPELINE_SECTIONS if bv.pipeline.get(k) != fv.pipeline.get(k)]
        if sections:
            add(
                "pipeline_changed",
                Severity.FLAG,
                f"tokenizer.json section(s) differ from the base: {', '.join(sections)}",
                "",
                {"sections": {k: {"base": show(bv.pipeline.get(k)), "derivative": show(fv.pipeline.get(k))} for k in sections}},
            )
    return result

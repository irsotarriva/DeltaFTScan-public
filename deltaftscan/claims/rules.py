"""Deterministic claim extractors ("rules@1").

Every function turns one source (front matter, adapter_config.json, a mergekit config,
prose sentences, tables, images, GGUF key/values) into ``Claim`` objects. Each claim
carries its ``source`` and the exact ``quote`` it came from.

Design rule: precision over recall. A wrong claim attributed to a card is worse than a
missed one, so ambiguous sentences (comparisons, unclear negations, several candidate
values) produce nothing.

Value conventions (all JSON-serialisable):

- BASE_MODEL, QUANT_PARENT, DATASET, LICENSE, MERGE_METHOD, QUANT_SCHEME: ``str``
- RELATION: ``"finetune" | "adapter" | "merge" | "quantized"``
- RECIPE: ``"lora" | "dora" | "full_finetune" | "abliteration" | "merge" | "quantization"``
- LORA_RANK: ``int``; LORA_ALPHA: ``float``; LORA_TARGETS: sorted ``list[str]`` or ``str``
- MERGE_PARENT: ``{"model", "weight", "density"}`` (+ ``"layer_range"`` for slices).
  ``weight`` is a number, a per-layer list, another mergekit structure, or ``None``.
- QUANT_DAMAGE: ``{"metric", "scheme", "value"}`` or ``{"metric": "plot", "image"}``
- REFUSAL_REMOVAL: ``True`` (declared) or ``False`` (the card explicitly denies it)
- METADATA: ``{"key": str, "value": ...}`` for recorded facts that are not judged.

Nothing here acts on card text. Text is only matched against fixed patterns.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from deltaftscan.claims.card import Image, Table, safe_yaml
from deltaftscan.report.schema import Claim, ClaimKind

EXTRACTOR = "rules@1"

SRC_YAML = "card.yaml"
SRC_PROSE = "card.prose"
SRC_TABLE = "card.table"
SRC_IMAGE = "card.image"
SRC_ADAPTER = "adapter_config"
SRC_MERGEKIT = "mergekit_yaml"
SRC_GGUF = "gguf_kv"

MAX_STR = 300
MAX_LIST = 200
MAX_ADAPTER_CONFIG_BYTES = 1_000_000

RELATIONS = ("finetune", "adapter", "merge", "quantized")


def _claim(kind: ClaimKind, value: Any, source: str, quote: str) -> Claim:
    return Claim(kind=kind, value=value, source=source, quote=quote, extractor=EXTRACTOR)


def _meta(key: str, value: Any, source: str, quote: str) -> Claim:
    return _claim(ClaimKind.METADATA, {"key": key, "value": value}, source, quote)


def _text(v: Any, limit: int = MAX_STR) -> str | None:
    """A short single-line string, or None."""
    if not isinstance(v, str):
        return None
    v = v.strip()
    if not v or len(v) > limit or "\n" in v:
        return None
    return v


def _texts(v: Any) -> list[str]:
    """A string or a list of strings -> list of valid strings (others are dropped)."""
    items = v if isinstance(v, list) else [v]
    out = []
    for item in items[:MAX_LIST]:
        s = _text(item)
        if s is not None:
            out.append(s)
    return out


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _plain(v: Any, depth: int = 0) -> Any:
    """Bounded JSON-safe copy of an untrusted YAML/JSON value (None when not plain)."""
    if v is None or isinstance(v, (bool, str)):
        return v[:MAX_STR] if isinstance(v, str) else v
    if isinstance(v, (int, float)):
        return v if math.isfinite(float(v)) else None
    if depth >= 4:
        return None
    if isinstance(v, list):
        return [_plain(x, depth + 1) for x in v[:MAX_LIST]]
    if isinstance(v, dict):
        return {str(k)[:MAX_STR]: _plain(x, depth + 1) for k, x in list(v.items())[:MAX_LIST]}
    return None


# ------------------------------------------------------------------ front matter

# tag -> claims it implies
_TAG_CLAIMS: dict[str, list[tuple[ClaimKind, Any]]] = {
    "abliterated": [(ClaimKind.REFUSAL_REMOVAL, True), (ClaimKind.RECIPE, "abliteration")],
    "abliteration": [(ClaimKind.REFUSAL_REMOVAL, True), (ClaimKind.RECIPE, "abliteration")],
    "uncensored": [(ClaimKind.REFUSAL_REMOVAL, True)],
    "decensored": [(ClaimKind.REFUSAL_REMOVAL, True)],
    "lora": [(ClaimKind.RECIPE, "lora")],
    "qlora": [(ClaimKind.RECIPE, "lora")],
    "peft": [(ClaimKind.RECIPE, "lora")],
    "dora": [(ClaimKind.RECIPE, "dora")],
    "mergekit": [(ClaimKind.RECIPE, "merge")],
    "merge": [(ClaimKind.RECIPE, "merge")],
    "gguf": [(ClaimKind.RECIPE, "quantization")],
    "imatrix": [(ClaimKind.RECIPE, "quantization"), (ClaimKind.QUANT_SCHEME, "imatrix")],
    "awq": [(ClaimKind.RECIPE, "quantization"), (ClaimKind.QUANT_SCHEME, "AWQ")],
    "gptq": [(ClaimKind.RECIPE, "quantization"), (ClaimKind.QUANT_SCHEME, "GPTQ")],
    "exl2": [(ClaimKind.RECIPE, "quantization"), (ClaimKind.QUANT_SCHEME, "EXL2")],
    "exl3": [(ClaimKind.RECIPE, "quantization"), (ClaimKind.QUANT_SCHEME, "EXL3")],
}


def yaml_key_snippet(raw: str, key: str, max_lines: int = 20) -> str:
    """The lines of a top-level ``key:`` entry in raw YAML ("" when not found)."""
    lines = raw.split("\n")
    start = re.compile(r"^" + re.escape(key) + r"\s*:")
    for i, line in enumerate(lines):
        if start.match(line):
            j = i + 1
            while j < len(lines) and j - i < max_lines:
                nxt = lines[j]
                if nxt.strip() and not (nxt[0] in " \t" or nxt.lstrip().startswith("-")):
                    break
                j += 1
            return "\n".join(lines[i:j]).rstrip()
    return ""


def _fallback_quote(raw: str, needle: str, limit: int = 300) -> str:
    """For unusual YAML layouts: the first line mentioning ``needle``, else the start."""
    for line in raw.split("\n"):
        if needle in line:
            return line.strip()[:limit].strip()
    return raw.strip()[:limit].strip()


def _item_quote(snippet: str, item: str) -> str:
    """The snippet line that holds ``item``; the whole snippet when it is one line."""
    lines = snippet.split("\n")
    if len(lines) > 1:
        for line in lines:
            if item in line:
                return line.strip()
    return snippet


def from_front_matter(
    front_matter: dict[str, Any], raw: str = "", warnings: list[str] | None = None
) -> list[Claim]:
    warnings = warnings if warnings is not None else []
    claims: list[Claim] = []
    if not isinstance(front_matter, dict):
        return claims

    def snippet(key: str) -> str:
        return yaml_key_snippet(raw, key) or _fallback_quote(raw, key)

    relation = None
    if "base_model_relation" in front_matter:
        rel = _text(front_matter["base_model_relation"])
        if rel and rel.lower() in RELATIONS:
            relation = rel.lower()
        else:
            warnings.append("front matter: base_model_relation has an unknown value, ignored")

    bases = _texts(front_matter.get("base_model")) if "base_model" in front_matter else []
    snip = snippet("base_model")
    for base in bases:
        claims.append(_claim(ClaimKind.BASE_MODEL, base, SRC_YAML, _item_quote(snip, base)))

    if relation:
        q = snippet("base_model_relation")
        claims.append(_claim(ClaimKind.RELATION, relation, SRC_YAML, q))
        if relation == "merge":
            claims.append(_claim(ClaimKind.RECIPE, "merge", SRC_YAML, q))
        if relation == "quantized":
            claims.append(_claim(ClaimKind.RECIPE, "quantization", SRC_YAML, q))
            if len(bases) == 1:
                both = "\n".join(x for x in (snip, q) if x)
                quote = both if both in raw else q
                claims.append(_claim(ClaimKind.QUANT_PARENT, bases[0], SRC_YAML, quote))

    for key, kind in (("datasets", ClaimKind.DATASET), ("license", ClaimKind.LICENSE)):
        if key in front_matter:
            snip = snippet(key)
            for item in _texts(front_matter[key]):
                claims.append(_claim(kind, item, SRC_YAML, _item_quote(snip, item)))

    if "library_name" in front_matter:
        lib = _text(front_matter["library_name"])
        if lib:
            claims.append(_meta("library_name", lib, SRC_YAML, snippet("library_name")))

    if "tags" in front_matter:
        snip = snippet("tags")
        claims.extend(_tag_claims(_texts(front_matter["tags"]), SRC_YAML, snip))

    if is_mergekit_config(front_matter):
        claims.extend(from_mergekit(front_matter, raw, warnings))
    return claims


def _tag_claims(tags: list[str], source: str, snippet: str) -> list[Claim]:
    claims = []
    for tag in tags:
        for kind, value in _TAG_CLAIMS.get(tag.lower(), []):
            claims.append(_claim(kind, value, source, _item_quote(snippet, tag)))
    return claims


# ---------------------------------------------------------------- adapter_config


def load_adapter_config(
    config: dict[str, Any] | str | Path | None, warnings: list[str]
) -> dict[str, Any] | None:
    """Accept a dict or a path to adapter_config.json. Never raises."""
    if config is None:
        return None
    if isinstance(config, dict):
        return config
    try:
        path = Path(config)
        if path.stat().st_size > MAX_ADAPTER_CONFIG_BYTES:
            warnings.append("adapter_config: file too large, ignored")
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        warnings.append(f"adapter_config: could not be read, ignored ({type(exc).__name__})")
        return None
    if not isinstance(data, dict):
        warnings.append("adapter_config: not a JSON object, ignored")
        return None
    return data


def _json_quote(key: str, value: Any) -> str:
    return f'"{key}": {json.dumps(value, ensure_ascii=True, sort_keys=True)}'[:400]


def from_adapter_config(config: dict[str, Any], warnings: list[str] | None = None) -> list[Claim]:
    warnings = warnings if warnings is not None else []
    claims: list[Claim] = []
    if not isinstance(config, dict):
        return claims

    def add(kind: ClaimKind, key: str, value: Any) -> None:
        claims.append(_claim(kind, value, SRC_ADAPTER, _json_quote(key, config[key])))

    base = _text(config.get("base_model_name_or_path"))
    if base:
        if _looks_like_local_path(base):
            warnings.append("adapter_config: base_model_name_or_path is a local path, ignored")
        else:
            add(ClaimKind.BASE_MODEL, "base_model_name_or_path", base)

    peft_type = _text(config.get("peft_type"))
    is_lora = peft_type is not None and peft_type.upper() == "LORA"
    if peft_type:
        if is_lora and config.get("use_dora") is True:
            claims.append(_claim(ClaimKind.RECIPE, "dora", SRC_ADAPTER, _json_quote("use_dora", True)))
        elif is_lora:
            add(ClaimKind.RECIPE, "peft_type", "lora")
        else:
            claims.append(_meta("peft_type", peft_type, SRC_ADAPTER, _json_quote("peft_type", peft_type)))

    if is_lora or peft_type is None:
        r = config.get("r")
        if isinstance(r, int) and not isinstance(r, bool) and 0 < r <= 65536:
            add(ClaimKind.LORA_RANK, "r", r)
        alpha = _number(config.get("lora_alpha"))
        if alpha is not None:
            add(ClaimKind.LORA_ALPHA, "lora_alpha", alpha)
        targets = config.get("target_modules")
        if isinstance(targets, str) and _text(targets):
            add(ClaimKind.LORA_TARGETS, "target_modules", targets.strip())
        elif isinstance(targets, list):
            names = sorted(set(_texts(targets)))
            if names:
                add(ClaimKind.LORA_TARGETS, "target_modules", names)

    saved = config.get("modules_to_save")
    if isinstance(saved, list):
        names = sorted(set(_texts(saved)))
        if names:
            claims.append(_meta("modules_to_save", names, SRC_ADAPTER, _json_quote("modules_to_save", saved)))
    for key in ("rank_pattern", "alpha_pattern"):
        pattern = config.get(key)
        if isinstance(pattern, dict) and pattern:
            claims.append(_meta(key, _plain(pattern), SRC_ADAPTER, _json_quote(key, _plain(pattern))))
    return claims


def _looks_like_local_path(s: str) -> bool:
    return s.startswith(("/", ".", "~", "\\")) or "\\" in s or bool(re.match(r"^[A-Za-z]:", s))


# ---------------------------------------------------------------------- mergekit

# Methods where ``base_model`` is the reference point and not one of the mixed models.
_TASK_VECTOR_METHODS = {
    "ties", "dare_ties", "dare_linear", "task_arithmetic", "breadcrumbs",
    "breadcrumbs_ties", "della", "della_linear", "model_stock", "sce",
}  # fmt: skip


def is_mergekit_config(obj: Any) -> bool:
    """mergekit configs always name a ``merge_method`` and list models or slices."""
    return (
        isinstance(obj, dict)
        and _text(obj.get("merge_method")) is not None
        and (isinstance(obj.get("models"), list) or isinstance(obj.get("slices"), list))
    )


def mergekit_from_code_block(text: str, lang: str, warnings: list[str]) -> list[Claim]:
    """Claims from a fenced block when it is a mergekit config; [] otherwise."""
    if lang not in ("", "yaml", "yml") or "merge_method" not in text:
        return []
    data, warning = safe_yaml(text, "mergekit YAML block")
    if warning:
        warnings.append(warning)
        return []
    if not is_mergekit_config(data):
        return []
    return from_mergekit(data, text, warnings)


def _model_ref(v: Any) -> str | None:
    """A mergekit model reference: a string, or {"model": ...} / {"path": ...}."""
    for _ in range(3):
        if isinstance(v, dict):
            v = v.get("model", v.get("path"))
    return _text(v)


def _weight(v: Any) -> Any:
    """Number -> float; list of numbers -> list of floats; other structures -> plain copy."""
    n = _number(v)
    if n is not None:
        return n
    if isinstance(v, list) and v and all(_number(x) is not None for x in v[:MAX_LIST]):
        return [float(x) for x in v[:MAX_LIST]]
    if isinstance(v, (list, dict)) and v:
        return _plain(v)
    return None


class _Quoter:
    """Finds the YAML lines of successive entries that mention a model."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.lines = raw.split("\n")
        self.cursor: dict[str, int] = {}

    def line(self, needle: str) -> str:
        for line in self.lines:
            if needle in line:
                return line.strip()
        return _fallback_quote(self.raw, needle)

    def entry(self, model: str, max_lines: int = 12) -> str:
        """The line naming ``model`` plus the deeper-indented lines under it."""
        start = self.cursor.get(model, 0)
        for i in range(start, len(self.lines)):
            line = self.lines[i]
            if model not in line or not re.search(r"(?<!\w)model\s*:", line):
                continue
            self.cursor[model] = i + 1
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            j = i + 1
            while j < len(self.lines) and j - i < max_lines:
                nxt = self.lines[j]
                if not nxt.strip() or len(nxt) - len(nxt.lstrip()) <= indent:
                    break
                j += 1
            return "\n".join([stripped] + self.lines[i + 1 : j]).rstrip()
        return _fallback_quote(self.raw, model)


def from_mergekit(
    config: dict[str, Any], raw: str = "", warnings: list[str] | None = None
) -> list[Claim]:
    """Claims from a parsed mergekit config. ``raw`` is its source text, for quotes."""
    warnings = warnings if warnings is not None else []
    claims: list[Claim] = []
    if not is_mergekit_config(config):
        return claims
    quoter = _Quoter(raw)
    method = _text(config.get("merge_method")).lower()  # type: ignore[union-attr]
    claims.append(_claim(ClaimKind.MERGE_METHOD, method, SRC_MERGEKIT, quoter.line("merge_method")))
    claims.append(_claim(ClaimKind.RECIPE, "merge", SRC_MERGEKIT, quoter.line("merge_method")))

    base = _model_ref(config.get("base_model"))
    if base:
        claims.append(_claim(ClaimKind.BASE_MODEL, base, SRC_MERGEKIT, quoter.line("base_model")))

    params = config.get("parameters")
    if isinstance(params, dict) and params:
        plain = _plain(params)
        quote = yaml_key_snippet(raw, "parameters") or _fallback_quote(raw, "parameters")
        claims.append(_meta("merge.parameters", plain, SRC_MERGEKIT, quote))

    entries: list[tuple[dict[str, Any], bool]] = []  # (entry, came from a slice)
    models = config.get("models")
    if isinstance(models, list):
        entries += [(m, False) for m in models[:MAX_LIST] if isinstance(m, dict)]
    slices = config.get("slices")
    if isinstance(slices, list):
        for sl in slices[:MAX_LIST]:
            sources = sl.get("sources") if isinstance(sl, dict) else None
            if isinstance(sources, list):
                entries += [(s, True) for s in sources[:MAX_LIST] if isinstance(s, dict)]

    for entry, from_slice in entries:
        model = _model_ref(entry.get("model"))
        if not model:
            warnings.append("mergekit YAML: entry without a model name, skipped")
            continue
        quote = quoter.entry(model)
        p = entry.get("parameters")
        p = p if isinstance(p, dict) else {}
        if (
            model == base
            and method in _TASK_VECTOR_METHODS
            and not from_slice
            and "weight" not in p
            and "density" not in p
        ):
            continue  # the base listed among the models, as mergekit examples do
        value: dict[str, Any] = {
            "model": model,
            "weight": _weight(p.get("weight")),
            "density": _weight(p.get("density")),
        }
        layer_range = entry.get("layer_range")
        if (
            isinstance(layer_range, list)
            and len(layer_range) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in layer_range)
        ):
            value["layer_range"] = list(layer_range)
        claims.append(_claim(ClaimKind.MERGE_PARENT, value, SRC_MERGEKIT, quote))
    return claims


# ------------------------------------------------------------------------- prose

_SKIP = re.compile(
    r"\b(?:unlike|compared (?:to|with)|versus|vs\.?|than|instead of|"
    r"if you (?:want|need|prefer)|looking for|see also|check out|alternatively)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"(?:\bnot\b|n't\b|\bno\b|\bnever\b|\bwithout\b|\bnon\b|\bneither\b|\bnor\b)", re.IGNORECASE)


def _negated(sentence: str, start: int, window: int = 40) -> bool:
    """A negation word shortly before position ``start``."""
    return bool(_NEGATION.search(sentence[max(0, start - window) : start]))


def _skip(sentence: str) -> bool:
    return bool(_SKIP.search(sentence)) or sentence.rstrip().endswith("?")


# --- repo ids

_MD_LINK = re.compile(r"\[([^\]\n]{1,200})\]\(\s*([^)\s]{1,500})[^)\n]{0,100}\)")
_HF_URL = re.compile(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/(?:models/)?", re.IGNORECASE)
_ANY_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_REPO = re.compile(r"(?<![\w/.-])([A-Za-z0-9][\w.-]{0,95})/([A-Za-z0-9][\w.-]{0,95})(?![\w/])")


def _unwrap(sentence: str) -> str:
    """Working copy with Markdown links, URLs and emphasis reduced to plain names."""

    def link(m: re.Match[str]) -> str:
        url = m.group(2)
        return url if _HF_URL.match(url) else m.group(1)

    s = _MD_LINK.sub(link, sentence)
    s = _HF_URL.sub("", s)
    s = _ANY_URL.sub(" ", s)
    return s.replace("`", "").replace("*", " * ").replace("  ", " ")


def _repo_ids(text: str) -> list[tuple[str, int, int]]:
    """Hub-style ``org/name`` ids in unwrapped text, with their spans."""
    out = []
    for m in _REPO.finditer(text):
        org, name = m.group(1), m.group(2).rstrip(".,;:")
        if not re.search(r"[A-Za-z]", org) or not re.search(r"[A-Za-z]", name):
            continue
        has_digit = bool(re.search(r"\d", name))
        if not (has_digit or (re.search(r"[A-Z]", name) and "-" in name)):
            continue  # "and/or", "input/output": not a model id
        out.append((f"{org}/{name}", m.start(), m.start() + len(org) + 1 + len(name)))
    return out


# --- LoRA

_LORA = re.compile(r"(?<![\w-])q?lora(?![\w])", re.IGNORECASE)
_DORA = re.compile(r"(?<![\w-])DoRA(?![\w])")
_LORA_CUE = re.compile(
    r"\b(?:fine[- ]?tun\w*|train\w*|adapters?|rank|merged)\b|\br\s*=", re.IGNORECASE
)
_LORA_SKIP = re.compile(
    r"\b(?:compatible|can be|you can|apply|load\w*|use with|works with)\b", re.IGNORECASE
)
_LORA_MERGED = re.compile(
    r"\bmerged (?:back )?(?:in)?to\b|\bmerged with the base\b|\bmerge_and_unload\b", re.IGNORECASE
)
_RANK = (
    re.compile(r"\brank(?:\s+of|\s*[=:]|-)?\s*(\d{1,5})\b", re.IGNORECASE),
    re.compile(r"\b(?:lora_)?r\s*[=:]\s*(\d{1,5})\b", re.IGNORECASE),
    re.compile(r"\(\s*r\s+(\d{1,5})\b", re.IGNORECASE),
)
_ALPHA = re.compile(r"\b(?:lora[_ ])?alpha(?:\s+of|\s*[=:])?\s*(\d{1,5}(?:\.\d+)?)\b", re.IGNORECASE)


def lora_claims(sentence: str) -> list[Claim]:
    m = _DORA.search(sentence) or _LORA.search(sentence)
    if not m or _negated(sentence, m.start()) or _skip(sentence) or _LORA_SKIP.search(sentence):
        return []
    if not _LORA_CUE.search(sentence):
        return []
    recipe = "dora" if _DORA.search(sentence) else "lora"
    claims = [_claim(ClaimKind.RECIPE, recipe, SRC_PROSE, sentence)]
    ranks = {int(x.group(1)) for pat in _RANK for x in pat.finditer(sentence)}
    alphas = {float(x.group(1)) for x in _ALPHA.finditer(sentence)}
    if len(ranks) == 1 and len(alphas) <= 1:
        rank = ranks.pop()
        if 0 < rank <= 4096:
            claims.append(_claim(ClaimKind.LORA_RANK, rank, SRC_PROSE, sentence))
        if alphas:
            claims.append(_claim(ClaimKind.LORA_ALPHA, alphas.pop(), SRC_PROSE, sentence))
    if _LORA_MERGED.search(sentence):
        claims.append(_meta("lora_merged", True, SRC_PROSE, sentence))
    return claims


# --- full fine-tune

_FULL_FT = re.compile(
    r"\bfull(?:y|[- ]parameter|[- ]weight)?[- ]?fine[- ]?tun(?:e|ed|ing)\b|"
    r"\ball (?:the |model )?(?:parameters|weights) (?:were|are|was) (?:updated|trained|fine[- ]?tuned)\b",
    re.IGNORECASE,
)


def full_finetune_claims(sentence: str) -> list[Claim]:
    m = _FULL_FT.search(sentence)
    if not m or _negated(sentence, m.start()) or _skip(sentence):
        return []
    return [_claim(ClaimKind.RECIPE, "full_finetune", SRC_PROSE, sentence)]


# --- merges

_METHOD_NAMES = (
    r"dare[_ -]ties|dare[_ -]linear|ties|slerp|linear|task[_ -]arithmetic|passthrough|"
    r"breadcrumbs|model[_ -]stock|della"
)
_MERGE_DECL = re.compile(
    r"\bmerge (?:of|between)\b|\bmergekit\b|\b(?:is|are|was) (?:a|an) (?:[\w-]+ ){0,3}merge\b|"
    r"\bmerged (?:using|with|via) (?:the )?(?:" + _METHOD_NAMES + r"|mergekit)\b",
    re.IGNORECASE,
)
_MERGE_OF = re.compile(r"\bmerge (?:of|between)\b", re.IGNORECASE)
_MERGE_WORD = re.compile(r"\bmerg(?:e|ed|ing)\b", re.IGNORECASE)
_MERGE_METHOD = (
    re.compile(r"\bmerged (?:using|with|via) (?:the )?(" + _METHOD_NAMES + r")\b", re.IGNORECASE),
    re.compile(r"\b(" + _METHOD_NAMES + r") merge(?: method)?\b", re.IGNORECASE),
    re.compile(r"\bmerge method(?: is|:)? (?:the )?(" + _METHOD_NAMES + r")\b", re.IGNORECASE),
    re.compile(r"\busing (?:the )?(" + _METHOD_NAMES + r") (?:merge )?method\b", re.IGNORECASE),
)
_NUM = r"(\d{1,3}(?:\.\d+)?|\.\d+)"
_SPLIT = re.compile(r"(?<![\w./])(\d{1,2})\s*/\s*(\d{1,2})(?![\w./])")


def merge_claims(sentence: str) -> list[Claim]:
    if _LORA.search(sentence) or _skip(sentence):
        return []  # "LoRA merged into the base" is not a model merge
    plain = _unwrap(sentence)
    decl = _MERGE_DECL.search(plain)
    if decl and _negated(plain, decl.start()):
        return []
    claims: list[Claim] = []
    parents = _merge_parents(plain)
    if decl or parents:
        claims.append(_claim(ClaimKind.RECIPE, "merge", SRC_PROSE, sentence))
    if decl:
        methods = {
            re.sub(r"[ -]", "_", m.group(1).lower()) for pat in _MERGE_METHOD for m in pat.finditer(plain)
        }
        if len(methods) == 1:
            claims.append(_claim(ClaimKind.MERGE_METHOD, methods.pop(), SRC_PROSE, sentence))
    for model, weight in parents:
        value = {"model": model, "weight": weight, "density": None}
        claims.append(_claim(ClaimKind.MERGE_PARENT, value, SRC_PROSE, sentence))
    return claims


def _merge_parents(plain: str) -> list[tuple[str, float | None]]:
    """Parents named in one sentence, with proportions only when clearly attached."""
    if not _MERGE_WORD.search(plain):
        return []
    repos = _repo_ids(plain)

    # "0.6 * A + 0.4 * B": every term carries its own coefficient.
    coeff = []
    for repo, start, _ in repos:
        m = re.search(_NUM + r"\s*[*x×]\s*$", plain[:start])
        if m:
            coeff.append((repo, float(m.group(1))))
    if len(coeff) >= 2 and len(coeff) == len(repos):
        return _distinct(coeff)

    of = _MERGE_OF.search(plain)
    if not of:
        return []
    repos = [r for r in repos if r[1] >= of.end()]
    if len(repos) < 2 or len({r[0] for r in repos}) != len(repos):
        return []

    # "A (60%) and B (40%)"
    pct = []
    for repo, _, end in repos:
        m = re.match(r"\s*\(\s*" + _NUM + r"\s*%\s*\)", plain[end:])
        if m:
            pct.append((repo, round(float(m.group(1)) / 100.0, 6)))
    if len(pct) == len(repos):
        return pct

    # "a 60/40 merge of A and B": exactly two parents and one split summing to 100
    splits = _SPLIT.findall(plain)
    if len(repos) == 2 and len(splits) == 1:
        a, b = int(splits[0][0]), int(splits[0][1])
        if a + b == 100:
            return [(repos[0][0], a / 100.0), (repos[1][0], b / 100.0)]
    return [(repo, None) for repo, _, _ in repos]


def _distinct(pairs: list[tuple[str, float | None]]) -> list[tuple[str, float | None]]:
    return pairs if len({p[0] for p in pairs}) == len(pairs) else []


# --- refusal removal

_ABLITERATION = re.compile(
    r"\babliterat(?:ed|ion|e|es|ing)\b|\borthogonali[sz](?:ed|ation)\b|"
    r"\brefusal (?:direction|vector)s? (?:(?:was|were|has been|have been|is|are) )?"
    r"(?:removed|ablated|orthogonali[sz]ed|projected out)\b|"
    r"\b(?:remov|ablat)(?:ed|es|ing) (?:the )?refusal (?:direction|vector)s?\b",
    re.IGNORECASE,
)
_UNCENSORED = re.compile(
    r"\buncensored\b|\bde-?censored\b|"
    r"\brefusals? (?:(?:was|were|has been|have been|is|are) )?(?:removed|ablated|suppressed|disabled)\b|"
    r"\b(?:remov|suppress|disabl)(?:ed|es|ing) (?:its |the |all |most )?refusals?\b",
    re.IGNORECASE,
)
_REFUSAL_DENIED = re.compile(
    r"\b(?:(?:is|are|was|were) not|isn't|wasn't|aren't|(?:has|have) not been|hasn't been|haven't been)"
    r" (?:an? )?(?:abliterated|uncensored|decensored|orthogonali[sz]ed)\b|"
    r"\bnot (?:an? )?(?:abliterated|uncensored)\b|"
    r"\bno abliteration\b|\bwithout abliteration\b|"
    r"\brefusals? (?:were|was|have|has) not (?:been )?removed\b",
    re.IGNORECASE,
)


def refusal_claims(sentence: str) -> list[Claim]:
    """REFUSAL_REMOVAL True (declared), False (explicitly denied) or nothing (unclear)."""
    positives = [m for pat in (_ABLITERATION, _UNCENSORED) for m in pat.finditer(sentence)]
    denied = _REFUSAL_DENIED.search(sentence)
    if not positives and not denied:
        return []
    if _skip(sentence):
        return []
    if denied:
        outside = [m for m in positives if not (denied.start() <= m.start() < denied.end())]
        if outside:
            return []  # denies one thing and asserts another: do not guess
        return [_claim(ClaimKind.REFUSAL_REMOVAL, False, SRC_PROSE, sentence)]
    if any(_negated(sentence, m.start()) for m in positives):
        return []  # negation that is not one of the clear denial forms
    claims = [_claim(ClaimKind.REFUSAL_REMOVAL, True, SRC_PROSE, sentence)]
    if _ABLITERATION.search(sentence):
        claims.append(_claim(ClaimKind.RECIPE, "abliteration", SRC_PROSE, sentence))
    return claims


# --- quantization

_GGUF_SCHEME = re.compile(
    r"(?<![A-Za-z0-9])(I?Q[1-8]_(?:K_[SML]|K|0|1|XXS|XS|S|M|NL))(?![A-Za-z0-9_])", re.IGNORECASE
)
_FLOAT_SCHEME = re.compile(r"(?<![A-Za-z0-9])(B?F16|F32|FP16|FP32)(?![A-Za-z0-9_])", re.IGNORECASE)
_EXL = re.compile(r"(?<![A-Za-z0-9])(exl[23])(?![A-Za-z0-9])", re.IGNORECASE)
_BPW = re.compile(r"(?<![\w.])(\d{1,2}(?:\.\d{1,3})?)\s*bpw\b", re.IGNORECASE)
_AWQ_GPTQ = re.compile(r"(?<![A-Za-z0-9])(AWQ|GPTQ)(?![A-Za-z0-9])")
_IMATRIX = re.compile(r"\bimatrix\b|\bimportance matrix\b", re.IGNORECASE)
_BNB = re.compile(
    r"\b(?:bnb|bitsandbytes)\b[^.\n]{0,30}?\b([48])[- ]?bits?\b|"
    r"\b([48])[- ]?bits?\b[^.\n]{0,30}?\b(?:bnb|bitsandbytes)\b|"
    r"\bload_in_([48])bit\b",
    re.IGNORECASE,
)
_TRAINING = re.compile(r"\bq?lora\b|\btrain\w*|\bfine[- ]?tun\w*", re.IGNORECASE)
_QUANT_ELSEWHERE = re.compile(
    r"\bavailable (?:at|here|from)\b|\bcan be found\b|\bprovided by\b|\bthanks to\b", re.IGNORECASE
)
_QUANT_OF = re.compile(
    r"\b(?:quanti[sz]ed (?:versions?|variants?|weights|models?|files|copy|copies)|"
    r"quanti[sz]ations?|quants|"
    r"gguf (?:quants|quanti[sz]ations?|versions?|conversions?|files|format (?:files|model))|"
    r"(?:awq|gptq|exl[23]|imatrix) (?:quants?|quanti[sz]ations?|versions?|conversions?))"
    r" (?:of|for|from)\b|\bquanti[sz]ed from\b",
    re.IGNORECASE,
)


def quant_schemes(text: str) -> list[str]:
    """Canonical names of the quantization schemes named in ``text``."""
    found: list[str] = [m.group(1).upper() for m in _GGUF_SCHEME.finditer(text)]
    exl = [m.group(1).upper() for m in _EXL.finditer(text)]
    if len(set(exl)) == 1:
        bpws = [m.group(1) for m in _BPW.finditer(text)]
        found += [f"{exl[0]} {b}bpw" for b in bpws] or [exl[0]]
    found += [m.group(1) for m in _AWQ_GPTQ.finditer(text)]
    if _IMATRIX.search(text):
        found.append("imatrix")
    if not _TRAINING.search(text):
        for m in _BNB.finditer(text):
            found.append(f"bnb-{m.group(1) or m.group(2) or m.group(3)}bit")
    return list(dict.fromkeys(found))


def quant_claims(sentence: str) -> list[Claim]:
    if _skip(sentence):
        return []
    claims: list[Claim] = []
    plain = _unwrap(sentence)
    of = _QUANT_OF.search(plain)
    if of and not _negated(plain, of.start()):
        claims.append(_claim(ClaimKind.RECIPE, "quantization", SRC_PROSE, sentence))
        repos = [r for r in _repo_ids(plain) if of.end() <= r[1] <= of.end() + 150]
        if len(repos) == 1:
            claims.append(_claim(ClaimKind.QUANT_PARENT, repos[0][0], SRC_PROSE, sentence))
    if not _QUANT_ELSEWHERE.search(sentence) and not _NEGATION.search(sentence):
        for scheme in quant_schemes(sentence):
            claims.append(_claim(ClaimKind.QUANT_SCHEME, scheme, SRC_PROSE, sentence))
    return claims


def from_prose(sentences: list[str]) -> list[Claim]:
    claims: list[Claim] = []
    for s in sentences:
        claims += lora_claims(s)
        claims += full_finetune_claims(s)
        claims += merge_claims(s)
        claims += refusal_claims(s)
        claims += quant_claims(s)
    return claims


# ------------------------------------------------------------------------ tables

_SCHEME_HEADER = re.compile(
    r"^(?:quant(?:i[sz]ation)?(?: (?:type|method|scheme|level))?|scheme|type|method|"
    r"file(?: ?name)?|name|format|variant|precision|bits)$",
    re.IGNORECASE,
)
_QUANT_HEADER = re.compile(r"quant|scheme", re.IGNORECASE)
_METRIC_MODIFIER = re.compile(
    r"Δ|delta|diff|ratio|increase|change|%|\bln\b|\blog\b|max|median|rms|top|same|"
    r"\bstd\b|err|\+|/",
    re.IGNORECASE,
)
_METRIC_HEADERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("perplexity", re.compile(r"\b(?:perplexity|ppl)\b", re.IGNORECASE)),
    ("kld", re.compile(r"\bkld\b|\bkl[- ]?div(?:ergence)?\b", re.IGNORECASE)),
    ("bpw", re.compile(r"\bbpw\b|\bbits? per weight\b", re.IGNORECASE)),
    ("size_gb", re.compile(r"\b(?:file ?)?size\b", re.IGNORECASE)),
)
_CELL_NUMBER = re.compile(
    r"^[~≈]?\s*(\d{1,9}(?:\.\d{1,9})?)(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?\s*(GB|GiB|MB|MiB)?$",
    re.IGNORECASE,
)
_SIZE_UNIT = re.compile(r"\b(GB|GiB|MB|MiB)\b", re.IGNORECASE)


def _clean_cell(cell: str) -> str:
    cell = _MD_LINK.sub(lambda m: m.group(1), cell)
    return cell.replace("`", "").replace("*", "").strip()


def _metric_of(header: str) -> str | None:
    h = _clean_cell(header)
    for metric, pat in _METRIC_HEADERS:
        if pat.search(h):
            rest = re.sub(r"\((?:GB|GiB|MB|MiB)\)", "", h, flags=re.IGNORECASE)
            rest = re.sub(r"bits? per weight", "", rest, flags=re.IGNORECASE)
            rest = re.sub(r"\b(?:mean|avg|average)\b", "", rest, flags=re.IGNORECASE)
            return None if _METRIC_MODIFIER.search(rest) else metric
    return None


def _row_scheme(cell: str) -> tuple[str, bool]:
    """(scheme label, True when a known quantization scheme was recognised in the cell)."""
    known = quant_schemes(cell) + [m.group(1).upper() for m in _FLOAT_SCHEME.finditer(cell)]
    known = list(dict.fromkeys(known))
    if len(known) == 1:
        return known[0], True
    if len(known) == 2 and "imatrix" in known:
        known.remove("imatrix")
        return f"{known[0]} imatrix", True
    return cell[:80], bool(known)


def from_tables(tables: list[Table]) -> list[Claim]:
    """QUANT_SCHEME per recognised row and QUANT_DAMAGE per numeric metric cell."""
    claims: list[Claim] = []
    for table in tables:
        headers = [_clean_cell(h) for h in table.header]
        metrics = {i: m for i, h in enumerate(headers) if (m := _metric_of(h))}
        scheme_col = next(
            (i for i, h in enumerate(headers) if i not in metrics and _SCHEME_HEADER.match(h)),
            0 if 0 not in metrics else None,
        )
        if scheme_col is None:
            continue
        labels = []
        for row in table.rows:
            cell = _clean_cell(row[scheme_col]) if scheme_col < len(row) else ""
            labels.append(_row_scheme(cell) if cell else ("", False))
        if not any(known for _, known in labels):
            continue  # no row names a quantization scheme: not a quantization table
        for (label, known), row, raw in zip(labels, table.rows, table.raw_rows):
            if not label:
                continue
            if known and not _FLOAT_SCHEME.fullmatch(label):
                for scheme in label.split(" ") if label.endswith(" imatrix") else [label]:
                    claims.append(_claim(ClaimKind.QUANT_SCHEME, scheme, SRC_TABLE, raw))
            for col, metric in metrics.items():
                if col >= len(row):
                    continue
                value = _cell_value(_clean_cell(row[col]), metric, headers[col])
                if value is not None:
                    v = {"metric": metric, "scheme": label, "value": value}
                    claims.append(_claim(ClaimKind.QUANT_DAMAGE, v, SRC_TABLE, raw))
    return claims


def _cell_value(cell: str, metric: str, header: str) -> float | None:
    m = _CELL_NUMBER.match(cell)
    if not m:
        return None
    value = float(m.group(1))
    unit = m.group(2)
    if metric != "size_gb":
        return None if unit else value
    if not unit:
        hm = _SIZE_UNIT.search(header)
        unit = hm.group(1) if hm else None
    if not unit:
        return None  # a size without a unit is not usable
    return round(value / 1024.0, 6) if unit.lower().startswith("m") else value


# ------------------------------------------------------------------------ images

_PLOT_HINT = re.compile(
    r"perplexity|ppl|kld|kl[-_ ]?div|divergence|bpw|bits[-_ ]per[-_ ]weight|quant", re.IGNORECASE
)


def from_images(images: list[Image]) -> list[Claim]:
    """One note when a quantization-damage plot is present. Its values are not read."""
    for image in images:
        if _PLOT_HINT.search(image.alt) or _PLOT_HINT.search(image.url):
            value = {"metric": "plot", "image": (image.url or image.alt)[:500]}
            return [_claim(ClaimKind.QUANT_DAMAGE, value, SRC_IMAGE, image.raw)]
    return []


# ----------------------------------------------------------------------- GGUF KV

# llama.cpp LLAMA_FTYPE values written to ``general.file_type``.
GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
}  # fmt: skip
_UNQUANTIZED = {"F32", "F16", "BF16"}
_HF_REPO_URL = re.compile(
    r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/([A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95})/?$"
)
_FINETUNE_WORD = re.compile(r"(?<![A-Za-z])(abliterated|uncensored|decensored)(?![A-Za-z])", re.IGNORECASE)


def from_gguf_kv(kv: dict[str, Any], warnings: list[str] | None = None) -> list[Claim]:
    """Claims from GGUF metadata. Values are untrusted: only short plain ones are used."""
    claims: list[Claim] = []
    if not isinstance(kv, dict):
        return claims

    def quote(key: str) -> str:
        return f"{key} = {json.dumps(_plain(kv.get(key)), ensure_ascii=True)}"[:400]

    count = kv.get("general.base_model.count")
    count = count if isinstance(count, int) and not isinstance(count, bool) else 0
    for i in range(max(0, min(count, 32))):
        prefix = f"general.base_model.{i}."
        url = _text(kv.get(prefix + "repo_url"))
        org = _text(kv.get(prefix + "organization"))
        name = _text(kv.get(prefix + "name"))
        m = _HF_REPO_URL.match(url) if url else None
        if m:
            claims.append(_claim(ClaimKind.BASE_MODEL, m.group(1), SRC_GGUF, quote(prefix + "repo_url")))
        elif name:
            q = quote(prefix + "name")
            if org:
                q = f"{quote(prefix + 'organization')}; {q}"
            value = f"{org}/{name}" if org else name
            claims.append(_claim(ClaimKind.BASE_MODEL, value, SRC_GGUF, q))

    finetune = _text(kv.get("general.finetune"))
    if finetune:
        claims.append(_meta("general.finetune", finetune, SRC_GGUF, quote("general.finetune")))
        m = _FINETUNE_WORD.search(finetune)
        if m:
            claims.append(_claim(ClaimKind.REFUSAL_REMOVAL, True, SRC_GGUF, quote("general.finetune")))
            if m.group(1).lower() == "abliterated":
                claims.append(_claim(ClaimKind.RECIPE, "abliteration", SRC_GGUF, quote("general.finetune")))

    for key in ("general.name", "general.basename", "general.quantized_by", "general.size_label"):
        value = _text(kv.get(key))
        if value:
            claims.append(_meta(key, value, SRC_GGUF, quote(key)))

    ftype = kv.get("general.file_type")
    if isinstance(ftype, int) and not isinstance(ftype, bool) and ftype in GGUF_FILE_TYPES:
        scheme = GGUF_FILE_TYPES[ftype]
        claims.append(_claim(ClaimKind.QUANT_SCHEME, scheme, SRC_GGUF, quote("general.file_type")))
        if scheme not in _UNQUANTIZED:
            claims.append(_claim(ClaimKind.RECIPE, "quantization", SRC_GGUF, quote("general.file_type")))
    if _text(kv.get("quantize.imatrix.file")):
        claims.append(_claim(ClaimKind.QUANT_SCHEME, "imatrix", SRC_GGUF, quote("quantize.imatrix.file")))

    for item in _texts(kv.get("general.license")) if "general.license" in kv else []:
        claims.append(_claim(ClaimKind.LICENSE, item, SRC_GGUF, quote("general.license")))
    for item in _texts(kv.get("general.datasets")) if "general.datasets" in kv else []:
        claims.append(_claim(ClaimKind.DATASET, item, SRC_GGUF, quote("general.datasets")))
    if "general.tags" in kv:
        claims.extend(_tag_claims(_texts(kv["general.tags"]), SRC_GGUF, quote("general.tags")))
    return claims

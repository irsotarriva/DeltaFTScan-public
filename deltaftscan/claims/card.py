"""Parse a Hugging Face model card (README.md) into safe, structured pieces.

The card is untrusted text. This module only splits it up; it never acts on what the
text says. Protections:

- YAML is loaded with a ``SafeLoader`` subclass that also rejects aliases (so an
  anchor/alias "bomb" cannot expand) and any non-standard tag (``!!python/object`` and
  friends raise inside the loader and become a warning).
- Size caps on the whole input, on single lines, on the front matter and on every YAML
  document. Anything over a cap is dropped and reported as a warning.
- Front matter is only recognised at the very first line of the file. A ``---`` block
  further down is body text.
- HTML comments are removed before the body is read: they are invisible on the rendered
  card, so nothing inside them counts as a declaration.

Nothing here raises on bad input; problems are returned in ``ParsedCard.warnings``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import yaml

MAX_INPUT_CHARS = 16_000_000  # hard cap before any processing
MAX_CARD_CHARS = 1_000_000  # cap on the text kept after long lines are dropped
MAX_LINE_CHARS = 10_000
MAX_FRONT_MATTER_CHARS = 64_000
MAX_YAML_CHARS = 64_000
MAX_SENTENCE_CHARS = 1_000
MAX_TABLE_ROWS = 2_000
MAX_TABLE_COLS = 64
MAX_CODE_BLOCKS = 500
MAX_IMAGES = 500


@dataclass
class CodeBlock:
    lang: str  # info string's first word, lower-cased; "" when absent
    text: str  # content between the fences, exact substring of the card


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    raw_rows: list[str]  # the source line of each row, for quotes


@dataclass
class Image:
    alt: str
    url: str
    raw: str  # the Markdown or HTML snippet, exact substring of the card


@dataclass
class ParsedCard:
    text: str = ""  # normalised card text (newlines unified, oversized lines removed)
    front_matter: dict[str, Any] = field(default_factory=dict)
    front_matter_raw: str = ""
    body: str = ""
    code_blocks: list[CodeBlock] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    images: list[Image] = field(default_factory=list)
    prose: list[str] = field(default_factory=list)  # paragraphs, headings, list items
    warnings: list[str] = field(default_factory=list)

    def sentences(self) -> list[str]:
        """Prose split into sentences. Each one is an exact substring of ``text``."""
        out: list[str] = []
        for unit in self.prose:
            for piece in _SENTENCE_SPLIT.split(unit):
                piece = piece.strip()
                if piece and len(piece) <= MAX_SENTENCE_CHARS:
                    out.append(piece)
        return out


# --------------------------------------------------------------------------- YAML


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses aliases. Tags outside the safe set already raise."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.events.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not accepted")
        return super().compose_node(parent, index)


def safe_yaml(text: str, what: str = "YAML") -> tuple[Any, str | None]:
    """Load one YAML document. Returns ``(value, None)`` or ``(None, warning)``."""
    if len(text) > MAX_YAML_CHARS:
        return None, f"{what}: larger than {MAX_YAML_CHARS} characters, ignored"
    loader = None
    try:
        loader = _StrictLoader(text)
        return loader.get_single_data(), None
    except yaml.YAMLError as exc:
        reason = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        return None, f"{what}: not valid safe YAML, ignored ({_ascii(str(reason))[:120]})"
    except Exception as exc:  # RecursionError on deep nesting, odd scalars, ...
        return None, f"{what}: could not be parsed, ignored ({type(exc).__name__})"
    finally:
        if loader is not None:
            loader.dispose()


def _ascii(s: str) -> str:
    return s.encode("ascii", "backslashreplace").decode("ascii")


# --------------------------------------------------------------------------- card

_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_UNIT_START = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d{1,3}[.)]\s|>)")
_HEADING = re.compile(r"^\s*#{1,6}\s")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_MD_IMAGE = re.compile(r"!\[([^\]\n]{0,300})\]\(\s*([^)\s]{1,2000})[^)\n]{0,300}\)")
_HTML_IMG = re.compile(r"<img\b[^>\n]{0,2000}>", re.IGNORECASE)
_ATTR_SRC = re.compile(r"""\bsrc\s*=\s*["']([^"'\n]{1,2000})["']""", re.IGNORECASE)
_ATTR_ALT = re.compile(r"""\balt\s*=\s*["']([^"'\n]{0,300})["']""", re.IGNORECASE)


def parse_card(text: str | None) -> ParsedCard:
    card = ParsedCard()
    if text is None:
        card.warnings.append("no model card")
        return card
    if not isinstance(text, str):
        card.warnings.append("model card is not text, ignored")
        return card

    card.text = _normalise(text, card.warnings)
    lines = card.text.split("\n")
    body_start = _split_front_matter(lines, card)
    body = "\n".join(lines[body_start:])
    card.body = body
    _parse_body(_strip_html_comments(body, card.warnings).split("\n"), card)
    return card


def _normalise(text: str, warnings: list[str]) -> str:
    if len(text) > MAX_INPUT_CHARS:
        warnings.append(f"card larger than {MAX_INPUT_CHARS} characters, truncated")
        text = text[:MAX_INPUT_CHARS]
    if text.startswith("﻿"):
        text = text[1:]
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    kept: list[str] = []
    dropped = 0
    total = 0
    truncated = False
    for line in text.split("\n"):
        if len(line) > MAX_LINE_CHARS:
            dropped += 1
            line = ""
        total += len(line) + 1
        if total > MAX_CARD_CHARS:
            truncated = True
            break
        kept.append(line)
    if dropped:
        warnings.append(f"{dropped} line(s) longer than {MAX_LINE_CHARS} characters ignored")
    if truncated:
        warnings.append(f"card longer than {MAX_CARD_CHARS} characters, rest ignored")
    return "\n".join(kept)


def _split_front_matter(lines: list[str], card: ParsedCard) -> int:
    """Fill the front matter fields; return the index of the first body line."""
    if not lines or lines[0].rstrip() != "---":
        return 0
    size = 0
    for i in range(1, len(lines)):
        if lines[i].rstrip() == "---":
            raw = "\n".join(lines[1:i])
            card.front_matter_raw = raw
            data, warning = safe_yaml(raw, "front matter")
            if warning:
                card.warnings.append(warning)
            elif data is None:
                pass  # empty front matter
            elif isinstance(data, dict):
                card.front_matter = data
            else:
                card.warnings.append("front matter: not a mapping, ignored")
            return i + 1
        size += len(lines[i]) + 1
        if size > MAX_FRONT_MATTER_CHARS:
            break
    card.warnings.append(
        f"front matter: no closing '---' within {MAX_FRONT_MATTER_CHARS} characters, "
        "treated as body text"
    )
    return 0


def _strip_html_comments(body: str, warnings: list[str]) -> str:
    if "<!--" not in body:
        return body
    out: list[str] = []
    pos = 0
    count = 0
    while True:
        start = body.find("<!--", pos)
        if start < 0:
            out.append(body[pos:])
            break
        out.append(body[pos:start])
        count += 1
        end = body.find("-->", start + 4)
        if end < 0:
            break  # unclosed comment hides the rest, as in a browser
        pos = end + 3
    warnings.append(f"{count} HTML comment(s) ignored (not visible on the rendered card)")
    return "\n\n".join(out)  # a comment always ends the surrounding paragraph


def _parse_body(lines: list[str], card: ParsedCard) -> None:
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            unit = "\n".join(paragraph).strip()
            if unit:
                card.prose.append(unit)
            paragraph.clear()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        fence = _FENCE_OPEN.match(line)
        if fence:
            flush()
            marker, lang = fence.group(1), fence.group(2).lower()[:40]
            j = i + 1
            while j < n and not _closes_fence(lines[j], marker):
                j += 1
            if len(card.code_blocks) < MAX_CODE_BLOCKS:
                card.code_blocks.append(CodeBlock(lang, "\n".join(lines[i + 1 : j])))
            i = j + 1
            continue

        header = _table_header(line, lines[i + 1]) if i + 1 < n else None
        if header:
            flush()
            rows: list[list[str]] = []
            raw_rows: list[str] = []
            j = i + 2
            while j < n and "|" in lines[j] and lines[j].strip():
                if len(rows) < MAX_TABLE_ROWS:
                    rows.append(_split_row(lines[j]))
                    raw_rows.append(lines[j].strip())
                j += 1
            card.tables.append(Table(header, rows, raw_rows))
            _find_images("\n".join(lines[i:j]), card)
            i = j
            continue

        if not line.strip():
            flush()
        else:
            if _UNIT_START.match(line):
                flush()
            paragraph.append(line)
            _find_images(line, card)
            if _HEADING.match(line):
                flush()
        i += 1
    flush()


def _closes_fence(line: str, marker: str) -> bool:
    s = line.strip()
    return len(s) >= len(marker) and set(s) == {marker[0]}


def _table_header(line: str, sep: str) -> list[str] | None:
    """Header cells when ``line`` + ``sep`` open a Markdown table with 2+ columns."""
    if "|" not in line or "-" not in sep or not _TABLE_SEP.match(sep):
        return None
    header = _split_row(line)
    if len(header) < 2 or len(_split_row(sep)) != len(header):
        return None
    return header


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip() for c in cells[:MAX_TABLE_COLS]]


def _find_images(text: str, card: ParsedCard) -> None:
    if "![" not in text and "<img" not in text.lower():
        return
    for m in _MD_IMAGE.finditer(text):
        if len(card.images) < MAX_IMAGES:
            card.images.append(Image(m.group(1).strip(), m.group(2), m.group(0)))
    for m in _HTML_IMG.finditer(text):
        src = _ATTR_SRC.search(m.group(0))
        alt = _ATTR_ALT.search(m.group(0))
        if len(card.images) < MAX_IMAGES:
            card.images.append(
                Image(alt.group(1).strip() if alt else "", src.group(1) if src else "", m.group(0))
            )

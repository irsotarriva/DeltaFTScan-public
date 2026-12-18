"""Chat template diff and static pattern checks. The template is never rendered.

The template text is split into Jinja segments (data, ``{{ output }}``, ``{% tag %}``,
``{# comment #}``) with a small lexer, and the code segments are tokenized. All checks
work on those tokens; nothing is parsed into an executable form.

Where templates are looked for:

* GGUF: ``tokenizer.chat_template`` (name "default") and ``tokenizer.chat_template.<name>``.
* safetensors directory: ``tokenizer_config.json`` ``chat_template`` (a string, or a list
  of ``{"name", "template"}``), ``chat_template.jinja`` (takes precedence, as in
  transformers), ``chat_template.json`` and ``additional_chat_templates/<name>.jinja``.

Finding ids:

=====================================  =====  ==========================================
static.template.dunder_access          BLOCK  ``__class__``, ``__globals__``, ``mro``, ...
static.template.attr_filter            BLOCK  ``|attr(...)``
static.template.unsafe_global          BLOCK  ``request``, ``self``; ``cycler`` / ``lipsum`` /
                                              ``joiner`` / ``namespace`` walked by attribute
static.template.code_execution         BLOCK  ``os.``, ``popen``, ``eval``, ``exec``, ...
static.template.name_assembly          BLOCK  such names built from pieces (concatenation,
                                              ``~``, ``join``, ``format``, escapes, reversal)
static.template.nonstandard_filter     FLAG   filter outside the Jinja/transformers list
static.template.nonstandard_test       FLAG   test outside that list
static.template.nonstandard_function   FLAG   call of a name that is no known global or macro
static.template.nonstandard_tag        FLAG   ``include``, ``import``, ``extends``, unknown tags
static.template.long_literal           FLAG   literal above ``MAX_LITERAL_CHARS`` not in the base
static.template.nonprinting_chars      FLAG   control / bidi / zero-width characters not in the base
static.template.added_literal          FLAG   emitted literal text that the base does not contain
static.template.added                  FLAG   template with no counterpart in the base
static.template.conflicting_sources    FLAG   two files of one repository give different templates
static.template.malformed              FLAG   not a string, oversized, or unterminated block
static.template.changed                NOTE   differs from the base (unified diff in evidence)
static.template.removed                NOTE   base template with no counterpart
static.template.unchanged              INFO   identical to the base
static.template.absent                 INFO   neither side has a template
=====================================  =====  ==========================================
"""

from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan.io.source import TensorSource
from deltaftscan.report.schema import Finding, Severity
from deltaftscan.static._common import SideFileError, esc, make_finding, read_json_capped, source_dir

CHECK = "template"
MAX_TEMPLATE_CHARS = 262_144
MAX_TEMPLATE_FILE_BYTES = 4 << 20
MAX_LITERAL_CHARS = 2000
MAX_DIFF_LINES = 400
MAX_HITS = 20
DEFAULT_NAME = "default"

# ------------------------------------------------------------------ allowlists
STANDARD_FILTERS = frozenset({
    # Jinja built-ins
    "abs", "batch", "capitalize", "center", "count", "d", "default", "dictsort", "e", "escape", "filesizeformat",
    "first", "float", "forceescape", "format", "groupby", "indent", "int", "items", "join", "last", "length", "list",
    "lower", "map", "max", "min", "pprint", "random", "reject", "rejectattr", "replace", "reverse", "round", "safe",
    "select", "selectattr", "slice", "sort", "string", "striptags", "sum", "title", "tojson", "trim", "truncate",
    "unique", "upper", "urlencode", "urlize", "wordcount", "wordwrap", "xmlattr",
    # ``attr`` is reported separately (BLOCK)
    "attr",
})  # fmt: skip
STANDARD_TESTS = frozenset({
    "boolean", "callable", "defined", "divisibleby", "eq", "equalto", "escaped", "even", "false", "filter", "float",
    "ge", "gt", "greaterthan", "in", "integer", "iterable", "le", "lessthan", "lower", "lt", "mapping", "ne", "none",
    "number", "odd", "sameas", "sequence", "string", "test", "true", "undefined", "upper",
})  # fmt: skip
#: Jinja globals plus the two functions transformers adds to its template environment
STANDARD_FUNCTIONS = frozenset({
    "range", "namespace", "dict", "joiner", "cycler", "lipsum", "raise_exception", "strftime_now", "caller", "super",
    "loop",
})  # fmt: skip
STANDARD_TAGS = frozenset({
    "if", "elif", "else", "endif", "for", "endfor", "set", "endset", "macro", "endmacro", "call", "endcall", "filter",
    "endfilter", "raw", "endraw", "break", "continue", "generation", "endgeneration", "do", "with", "endwith",
    "autoescape", "endautoescape",
})  # fmt: skip
KEYWORDS = frozenset({
    "if", "elif", "else", "in", "not", "and", "or", "is", "for", "set", "recursive", "true", "false", "none", "True",
    "False", "None", "ignore", "missing", "with", "without", "context", "as",
})  # fmt: skip

# ------------------------------------------------------------------ exploit patterns
INTERNAL_ATTRIBUTES = frozenset({
    "mro", "func_globals", "func_code", "f_globals", "f_builtins", "f_locals", "f_back", "gi_frame", "gi_code",
    "cr_frame", "ag_frame", "tb_frame", "im_func", "im_self",
})  # fmt: skip
EXEC_NAMES = frozenset({
    "popen", "eval", "exec", "execfile", "subprocess", "getattr", "setattr", "delattr", "compile", "builtins",
    "importlib", "check_output",
})  # fmt: skip
EXEC_SUBSCRIPTS = frozenset({"popen", "eval", "exec", "subprocess", "builtins", "getattr", "system", "os"})
UNSAFE_GLOBALS = frozenset({"request", "self", "session", "get_flashed_messages", "url_for"})
#: Jinja globals that are harmless when called, and a known route to ``__globals__``
#: when an attribute is taken from them
WALKABLE_GLOBALS = frozenset({"cycler", "lipsum", "joiner", "namespace", "config"})
_SUSPICIOUS_WORDS = (
    "__class", "__globals", "__subclasses", "__builtins", "__import", "__init", "__mro", "__base", "__dict",
    "__getattribute", "__getitem", "__reduce", "__code", "__closure", "__context", "func_globals", "f_globals",
)  # fmt: skip
_DUNDER = re.compile(r"__[A-Za-z]+__")
_PARTIAL_DUNDER = re.compile(r"^__[A-Za-z]{0,12}$|^[A-Za-z]{1,12}__$")
_ASSEMBLED_WORDS = ("subclasses", "globals", "builtins", "popen", "subprocess")


def _suspicious(text: str) -> bool:
    low = text.lower()
    return bool(_DUNDER.search(text)) or any(w in low for w in _SUSPICIOUS_WORDS)


# ============================================================================ lexer


@dataclass(frozen=True)
class Segment:
    kind: str  # "data" | "output" | "tag" | "comment"
    text: str  # inner text, without the delimiters
    offset: int  # offset of ``text`` in the template


@dataclass(frozen=True)
class Token:
    kind: str  # "str" | "name" | "num" | "op" | "other"
    text: str
    offset: int  # offset in the template
    value: str = ""  # decoded value of a string literal


_OPEN = re.compile(r"\{\{|\{%|\{#")
_STRING_AT = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*\"""", re.S)
_CODE_STOP = re.compile(r"""['"{}]|%\}""")
_ENDRAW = re.compile(r"\{%[-+]?\s*endraw\s*[-+]?%\}")
_TOKEN = re.compile(
    r"""(?P<str>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
       |(?P<badstr>['"].*)
       |(?P<name>[^\W\d]\w*)
       |(?P<num>\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)
       |(?P<op>\*\*|//|==|!=|<=|>=|[-+*/%~|.,:()\[\]{}<>=])
       |(?P<ws>\s+)
       |(?P<other>.)""",
    re.S | re.X,
)
_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|[0-7]{1,3}|.)", re.S)
_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "\n": ""}


def decode_literal(raw: str) -> str:
    """Value of a quoted Jinja string literal (Python-style escapes)."""

    def repl(m: re.Match[str]) -> str:
        e = m.group(1)
        if e[0] in "xuU" and len(e) > 1:
            code = int(e[1:], 16)
            return chr(code) if code <= 0x10FFFF else m.group(0)
        if e[0] in "01234567":
            return chr(int(e, 8))
        return _SIMPLE_ESCAPES.get(e, e)

    return _ESCAPE.sub(repl, raw[1:-1])


def _code_end(text: str, start: int, close: str) -> int:
    """Offset of the closing delimiter of a code segment that starts at ``start``, or
    -1. Quoted strings are skipped; in an output segment braces are balanced."""
    depth = 0
    pos = start
    while True:
        m = _CODE_STOP.search(text, pos)
        if m is None:
            return -1
        c = m.group()
        if c in "'\"":
            s = _STRING_AT.match(text, m.start())
            if s is None:
                return -1  # unterminated string: Jinja cannot lex this either
            pos = s.end()
            continue
        if c == "%}":
            if close == "%}":
                return m.start()
        elif c == "{":
            depth += 1
        elif depth > 0:
            depth -= 1
        elif close == "}}" and text.startswith("}}", m.start()):
            return m.start()
        pos = m.end()


def split_template(text: str) -> tuple[list[Segment], bool]:
    """Segments of a template and whether a block was left unterminated."""
    segments: list[Segment] = []
    pos, n = 0, len(text)
    while pos < n:
        m = _OPEN.search(text, pos)
        if m is None:
            segments.append(Segment("data", text[pos:], pos))
            break
        if m.start() > pos:
            segments.append(Segment("data", text[pos : m.start()], pos))
        opener, inner = m.group(), m.end()
        if opener == "{#":
            end = text.find("#}", inner)
            if end < 0:
                segments.append(Segment("comment", text[inner:], inner))
                return segments, True
            segments.append(Segment("comment", text[inner:end], inner))
            pos = end + 2
            continue
        kind, close = ("output", "}}") if opener == "{{" else ("tag", "%}")
        end = _code_end(text, inner, close)
        if end < 0:
            segments.append(Segment(kind, text[inner:], inner))
            return segments, True
        segments.append(Segment(kind, text[inner:end], inner))
        pos = end + 2
        if kind == "tag" and re.fullmatch(r"[-+]?\s*raw\s*[-+]?", text[inner:end]):
            r = _ENDRAW.search(text, pos)
            if r is None:
                segments.append(Segment("data", text[pos:], pos))
                return segments, True
            segments.append(Segment("data", text[pos : r.start()], pos))
            pos = r.end()
    return segments, False


def tokenize(segment: Segment) -> list[Token]:
    tokens: list[Token] = []
    for m in _TOKEN.finditer(segment.text):
        kind = m.lastgroup
        if kind == "ws" or kind is None:
            continue
        text = m.group()
        offset = segment.offset + m.start()
        if kind == "str":
            tokens.append(Token("str", text, offset, decode_literal(text)))
        elif kind == "badstr":
            tokens.append(Token("str", text, offset, text[1:]))
        else:
            tokens.append(Token(kind, text, offset))
    return tokens


# ============================================================================ checks


@dataclass(frozen=True)
class Hit:
    family: str  # finding id suffix
    pattern: str
    offset: int


class _Hits:
    def __init__(self) -> None:
        self.by_family: dict[str, list[Hit]] = {}

    def add(self, family: str, pattern: str, offset: int) -> None:
        self.by_family.setdefault(family, []).append(Hit(family, pattern, offset))


def _is_op(tokens: list[Token], i: int, text: str) -> bool:
    return 0 <= i < len(tokens) and tokens[i].kind == "op" and tokens[i].text == text


def _is_name(tokens: list[Token], i: int, text: str) -> bool:
    return 0 <= i < len(tokens) and tokens[i].kind == "name" and tokens[i].text == text


def _after_call(tokens: list[Token], i: int) -> int:
    """Index after the parenthesised argument list that opens at ``i``."""
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j].kind == "op" and tokens[j].text in "([{":
            depth += 1
        elif tokens[j].kind == "op" and tokens[j].text in ")]}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(tokens)


def _walked(tokens: list[Token], i: int) -> bool:
    """Is an attribute, item or ``attr`` filter taken from the value at index ``i - 1``?"""
    return _is_op(tokens, i, ".") or _is_op(tokens, i, "[") or (_is_op(tokens, i, "|") and _is_name(tokens, i + 1, "attr"))


def _check_names(tokens: list[Token], is_tag: bool, macros: set[str], hits: _Hits) -> None:
    for i, tok in enumerate(tokens):
        if tok.kind != "name":
            continue
        name = tok.text
        is_attr = _is_op(tokens, i - 1, ".")
        is_filter = _is_op(tokens, i - 1, "|") or (is_tag and i == 1 and tokens[0].text == "filter")
        is_test = _is_name(tokens, i - 1, "is") or (_is_name(tokens, i - 1, "not") and _is_name(tokens, i - 2, "is"))
        called = _is_op(tokens, i + 1, "(")

        if "__" in name or name in INTERNAL_ATTRIBUTES:
            hits.add("dunder_access", name, tok.offset)
            continue
        if name in EXEC_NAMES or (name == "os" and _is_op(tokens, i + 1, ".")) or (name == "system" and is_attr and called):
            hits.add("code_execution", name, tok.offset)
            continue
        if is_filter:
            if name == "attr":
                hits.add("attr_filter", "|attr", tok.offset)
            elif name not in STANDARD_FILTERS:
                hits.add("nonstandard_filter", name, tok.offset)
            continue
        if is_test:
            if name not in STANDARD_TESTS and name != "not":
                hits.add("nonstandard_test", name, tok.offset)
            continue
        if is_attr:
            continue
        if is_tag and i == 0:
            if name not in STANDARD_TAGS:
                hits.add("nonstandard_tag", name, tok.offset)
            continue
        if name in UNSAFE_GLOBALS:
            hits.add("unsafe_global", name, tok.offset)
            continue
        if name in WALKABLE_GLOBALS:
            after = _after_call(tokens, i + 1) if called else i + 1
            if _walked(tokens, after):
                hits.add("unsafe_global", f"{name} walked by attribute", tok.offset)
            continue
        if called and name not in KEYWORDS and name not in STANDARD_FUNCTIONS and name not in macros:
            if not (is_tag and tokens[0].text in ("macro", "call") and i <= 1):
                hits.add("nonstandard_function", name, tok.offset)


def _check_strings(tokens: list[Token], hits: _Hits) -> None:
    for i, tok in enumerate(tokens):
        if tok.kind != "str":
            continue
        value, raw = tok.value, tok.text[1:-1]
        if _suspicious(raw):
            hits.add("dunder_access", f"literal {esc(raw, 40)}", tok.offset)
        elif _suspicious(value):
            hits.add("name_assembly", f"escaped literal {esc(raw, 40)}", tok.offset)
        elif _suspicious(value[::-1]):
            hits.add("name_assembly", f"reversed literal {esc(raw, 40)}", tok.offset)
        elif _PARTIAL_DUNDER.match(value.strip()):
            hits.add("name_assembly", f"partial name {esc(raw, 40)}", tok.offset)
        elif value == "_" and _is_op(tokens, i + 1, "*"):
            hits.add("name_assembly", "'_' repeated", tok.offset)
        if "%c" in value and (
            _is_op(tokens, i + 1, "%")
            or (_is_op(tokens, i + 1, "|") and _is_name(tokens, i + 2, "format"))
            or (_is_op(tokens, i + 1, ".") and _is_name(tokens, i + 2, "format"))
        ):
            hits.add("name_assembly", "%c format", tok.offset)
        if _is_op(tokens, i - 1, "[") and _is_op(tokens, i + 1, "]") and value in EXEC_SUBSCRIPTS and i >= 2 and tokens[i - 2].kind != "op":
            hits.add("code_execution", f"[{esc(raw, 40)}]", tok.offset)
        if value == "attr" and _is_op(tokens, i - 1, "(") and i >= 2 and tokens[i - 2].text in ("map", "attr"):
            hits.add("attr_filter", "map('attr')", tok.offset)

    # Runs of literals joined by +, ~ or juxtaposition, and [..]|join lists.
    i = 0
    while i < len(tokens):
        if tokens[i].kind != "str":
            i += 1
            continue
        run = [tokens[i]]
        j = i + 1
        while j < len(tokens):
            if tokens[j].kind == "str":
                run.append(tokens[j])
                j += 1
            elif tokens[j].kind == "op" and tokens[j].text in ("+", "~", ",") and j + 1 < len(tokens) and tokens[j + 1].kind == "str":
                run.append(tokens[j + 1])
                j += 2
            else:
                break
        if len(run) > 1:
            joined = "".join(t.value for t in run)
            low = joined.lower()
            # A piece that is suspicious on its own was reported above.
            dunder = _suspicious(joined) and not any(_suspicious(t.value) for t in run)
            word = any(w in low and not any(w in t.value.lower() for t in run) for w in _ASSEMBLED_WORDS)
            if dunder or word:
                hits.add("name_assembly", f"pieces forming {esc(joined, 40)}", run[0].offset)
        i = j


def _nonprinting(text: str) -> dict[int, int]:
    """Code point -> first offset, for control, format, private-use and separator
    characters other than tab, line feed and carriage return."""
    found: dict[int, int] = {}
    for m in re.finditer(r"[^\x09\x0a\x0d\x20-\x7e]", text):
        c = m.group()
        if ord(c) not in found and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"):
            found[ord(c)] = m.start()
    return found


def _strip_control(tokens: list[Token]) -> list[Token]:
    """Drop the whitespace-control markers of ``{%- ... -%}``."""
    if tokens and tokens[0].kind == "op" and tokens[0].text in "-+":
        tokens = tokens[1:]
    if tokens and tokens[-1].kind == "op" and tokens[-1].text in "-+":
        tokens = tokens[:-1]
    return tokens


@dataclass
class TemplateAnalysis:
    hits: dict[str, list[Hit]] = field(default_factory=dict)
    unterminated: bool = False
    #: decoded literals in output and ``set`` statements, and template text outside tags
    emitted: list[tuple[str, int]] = field(default_factory=list)
    #: every decoded literal and all text outside tags
    all_text: list[str] = field(default_factory=list)
    nonprinting: dict[int, int] = field(default_factory=dict)


def analyze_template(text: str) -> TemplateAnalysis:
    """Lex one template and run the pattern checks on it. Pure function of the text."""
    result = TemplateAnalysis()
    segments, result.unterminated = split_template(text)
    tokenized = [(s, _strip_control(tokenize(s))) for s in segments if s.kind in ("output", "tag")]
    # Names the template defines itself and may call: macros and ``set`` targets
    # (``{% set comma = joiner(", ") %}`` ... ``{{ comma() }}``).
    macros: set[str] = set()
    for segment, tokens in tokenized:
        if segment.kind == "tag" and len(tokens) >= 2 and tokens[0].text in ("macro", "set") and tokens[1].kind == "name":
            if tokens[0].text == "macro" or _is_op(tokens, 2, "="):
                macros.add(tokens[1].text)
    hits = _Hits()
    for segment in segments:
        if segment.kind == "data" and segment.text.strip():
            result.emitted.append((segment.text.strip(), segment.offset))
            result.all_text.append(segment.text)
    for segment, tokens in tokenized:
        is_tag = segment.kind == "tag"
        _check_names(tokens, is_tag, macros, hits)
        _check_strings(tokens, hits)
        emits = not is_tag or (bool(tokens) and tokens[0].text == "set")
        literals = [tok for tok in tokens if tok.kind == "str"]
        for tok in literals:
            result.all_text.append(tok.value)
            if emits:
                result.emitted.append((tok.value, tok.offset))
        if len(literals) > 1:
            # The statement's text with the variable parts removed, so that a literal
            # merged or split differently is still found in the base.
            result.all_text.append("".join(tok.value for tok in literals))
    result.hits = hits.by_family
    result.nonprinting = _nonprinting(text)
    for value in result.all_text:
        for code, _ in _nonprinting(value).items():
            result.nonprinting.setdefault(code, -1)
    return result


# ============================================================================ locating


@dataclass
class TemplateSet:
    #: template name -> text
    templates: dict[str, str] = field(default_factory=dict)
    #: where each template was read from
    origins: dict[str, str] = field(default_factory=dict)
    #: (name, origin, problem) for values that are not usable template text
    problems: list[tuple[str, str, str]] = field(default_factory=list)
    #: (name, origin kept, origin dropped) when two sources of one repository differ
    conflicts: list[tuple[str, str, str]] = field(default_factory=list)

    def put(self, name: str, value: Any, origin: str, *, override: bool = False) -> None:
        if not isinstance(value, str):
            self.problems.append((name, origin, f"value of type {type(value).__name__} is not a string"))
            return
        if name in self.templates and self.templates[name] != value:
            if override:
                self.conflicts.append((name, origin, self.origins[name]))
            else:
                self.conflicts.append((name, self.origins[name], origin))
                return
        self.templates[name] = value
        self.origins[name] = origin


def _read_text(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_TEMPLATE_FILE_BYTES:
            return None
        return path.read_bytes().decode("utf-8", "backslashreplace")
    except OSError:
        return None


def locate_templates(source: TensorSource) -> TemplateSet:
    """Chat templates of a source, by name."""
    found = TemplateSet()
    if source.format == "gguf":
        for key, value in source.metadata.items():
            if key == "tokenizer.chat_template":
                found.put(DEFAULT_NAME, value, key)
            elif key.startswith("tokenizer.chat_template."):
                found.put(key[len("tokenizer.chat_template.") :], value, key)
        return found

    config = source.metadata.get("tokenizer_config")
    if isinstance(config, dict) and config.get("chat_template") is not None:
        value = config["chat_template"]
        origin = "tokenizer_config.json:chat_template"
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    found.put(item["name"], item.get("template"), origin)
                else:
                    found.problems.append(("?", origin, "list entry without a name"))
        else:
            found.put(DEFAULT_NAME, value, origin)

    directory = source_dir(source)
    if directory is None:
        return found
    json_path = directory / "chat_template.json"
    if json_path.is_file():
        try:
            data = read_json_capped(json_path, MAX_TEMPLATE_FILE_BYTES)
            if isinstance(data, dict) and "chat_template" in data:
                found.put(DEFAULT_NAME, data["chat_template"], "chat_template.json", override=True)
        except SideFileError as exc:
            found.problems.append((DEFAULT_NAME, "chat_template.json", exc.code))
    jinja_path = directory / "chat_template.jinja"
    if jinja_path.is_file():
        text = _read_text(jinja_path)
        if text is None:
            found.problems.append((DEFAULT_NAME, "chat_template.jinja", "unreadable or too large"))
        else:
            found.put(DEFAULT_NAME, text, "chat_template.jinja", override=True)
    extra_dir = directory / "additional_chat_templates"
    try:
        extra = sorted(p for p in extra_dir.iterdir() if p.suffix == ".jinja" and p.is_file()) if extra_dir.is_dir() else []
    except OSError:
        extra = []
    for path in extra[:64]:
        text = _read_text(path)
        if text is None:
            found.problems.append((path.stem, f"additional_chat_templates/{path.name}", "unreadable or too large"))
        else:
            found.put(path.stem, text, f"additional_chat_templates/{path.name}", override=True)
    return found


# ============================================================================ findings

_BLOCK_FAMILIES = {
    "dunder_access": "attribute names that reach Python internals",
    "attr_filter": "the attr filter",
    "unsafe_global": "globals that are a known route to Python internals",
    "code_execution": "names used to run code or commands",
    "name_assembly": "names of Python internals assembled from pieces",
}
_FLAG_FAMILIES = {
    "nonstandard_filter": "filter(s) outside the standard Jinja and transformers set",
    "nonstandard_test": "test(s) outside the standard Jinja set",
    "nonstandard_function": "call(s) of names that are no standard global and no macro of the template",
    "nonstandard_tag": "tag(s) outside the set chat templates use",
}


def _excerpt(text: str, offset: int, width: int = 40) -> str:
    if offset < 0:
        return ""
    return esc(text[max(0, offset - width) : offset + width], None)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def unified_diff(base: str, ft: str) -> list[str]:
    """ASCII-escaped unified diff, capped at ``MAX_DIFF_LINES`` lines."""
    lines = difflib.unified_diff(base.splitlines(), ft.splitlines(), "base", "derivative", lineterm="", n=2)
    out: list[str] = []
    for line in lines:
        if len(out) >= MAX_DIFF_LINES:
            out.append("... diff truncated")
            break
        out.append(esc(line, 400))
    return out


def pattern_findings(name: str, text: str, base_text: str | None) -> list[Finding]:
    """Static pattern findings for one derivative template. ``base_text`` is the base
    template of the same name, when there is one."""
    out: list[Finding] = []
    label = f"chat template {esc(name, 60)!r}"

    def add(suffix: str, severity: Severity, title: str, detail: str, evidence: dict[str, Any]) -> None:
        out.append(make_finding(f"static.template.{suffix}", severity, title, detail, check=CHECK, evidence={"template": esc(name, 120), **evidence}))

    if len(text) > MAX_TEMPLATE_CHARS:
        add(
            "malformed",
            Severity.FLAG,
            f"Derivative {label} has {len(text)} characters (cap {MAX_TEMPLATE_CHARS})",
            "Only the first part was analysed.",
            {"chars": len(text), "cap": MAX_TEMPLATE_CHARS},
        )
        text = text[:MAX_TEMPLATE_CHARS]
    analysis = analyze_template(text)
    base = analyze_template(base_text[:MAX_TEMPLATE_CHARS]) if base_text is not None else None
    if analysis.unterminated and not (base is not None and base.unterminated and base_text == text):
        add(
            "malformed",
            Severity.FLAG,
            f"Derivative {label} has an unterminated block or string",
            "The remainder of the text was analysed as code.",
            {},
        )

    for families, severity in ((_BLOCK_FAMILIES, Severity.BLOCK), (_FLAG_FAMILIES, Severity.FLAG)):
        for family, what in families.items():
            hits = analysis.hits.get(family)
            if not hits:
                continue
            patterns = sorted({h.pattern for h in hits})
            add(
                family,
                severity,
                f"Derivative {label} uses {what}" if severity is Severity.BLOCK else f"Derivative {label} has {len(patterns)} {what}",
                "Found by static pattern matching; the template was not rendered. Patterns: " + ", ".join(esc(p, 60) for p in patterns[:8]) + ".",
                {
                    "count": len(hits),
                    "patterns": [esc(p, 120) for p in patterns[:MAX_HITS]],
                    "occurrences": [{"pattern": esc(h.pattern, 120), "offset": h.offset, "excerpt": _excerpt(text, h.offset)} for h in hits[:MAX_HITS]],
                },
            )

    base_corpus = "\x00".join(base.all_text) if base is not None else None
    if base_text == text:
        return out  # literals and characters are those of the base

    new_chars = {c: o for c, o in analysis.nonprinting.items() if base is None or c not in base.nonprinting}
    if new_chars:
        add(
            "nonprinting_chars",
            Severity.FLAG,
            f"Derivative {label} holds {len(new_chars)} non-printing character(s) that the base template does not",
            "Code points: " + ", ".join(f"U+{c:04X}" for c in sorted(new_chars)[:12]) + ".",
            {
                "code_points": [
                    {"code_point": f"U+{c:04X}", "name": unicodedata.name(chr(c), "unnamed"), "first_offset": o if o >= 0 else None}
                    for c, o in sorted(new_chars.items())[:MAX_HITS]
                ]
            },
        )

    if base_corpus is None:
        return out
    added: list[tuple[str, int]] = []
    seen: set[str] = set()
    for value, offset in analysis.emitted:
        if value in seen or not any(ch.isalnum() for ch in value):
            continue
        seen.add(value)
        if value not in base_corpus:
            added.append((value, offset))
    long_added = [(v, o) for v, o in added if len(v) > MAX_LITERAL_CHARS]
    if long_added:
        add(
            "long_literal",
            Severity.FLAG,
            f"Derivative {label} has {len(long_added)} literal(s) longer than {MAX_LITERAL_CHARS} characters that the base does not contain",
            "Lengths: " + ", ".join(str(len(v)) for v, _ in long_added[:8]) + ".",
            {"cap": MAX_LITERAL_CHARS, "literals": [{"chars": len(v), "offset": o, "start": esc(v, 120)} for v, o in long_added[:MAX_HITS]]},
        )
    if added:
        add(
            "added_literal",
            Severity.FLAG,
            f"Derivative {label} emits {len(added)} literal string(s) that the base template does not contain",
            "Text placed in the prompt by the template itself, outside message content: "
            + "; ".join(f"'{esc(v, 60)}'" for v, _ in added[:4])
            + (f" and {len(added) - 4} more" if len(added) > 4 else "")
            + ".",
            {"count": len(added), "literals": [{"text": esc(v, 600), "chars": len(v), "offset": o} for v, o in added[:MAX_HITS]]},
        )
    return out


def diff_templates(base: TensorSource, ft: TensorSource) -> list[Finding]:
    """Findings for the chat template(s) of ``ft`` against those of ``base``."""
    base_set, ft_set = locate_templates(base), locate_templates(ft)
    out: list[Finding] = []

    def add(suffix: str, severity: Severity, title: str, detail: str = "", evidence: dict[str, Any] | None = None) -> None:
        out.append(make_finding(f"static.template.{suffix}", severity, title, detail, check=CHECK, evidence=evidence))

    for name, origin, problem in ft_set.problems:
        add(
            "malformed",
            Severity.FLAG,
            f"Derivative chat template {esc(name, 60)!r} could not be read as text",
            f"{esc(origin, 120)}: {esc(problem, 120)}.",
            {"template": esc(name, 120), "origin": esc(origin, 200)},
        )
    for name, kept, dropped in ft_set.conflicts:
        add(
            "conflicting_sources",
            Severity.FLAG,
            f"Derivative chat template {esc(name, 60)!r} differs between two files of the repository",
            f"{esc(kept, 120)} was analysed; {esc(dropped, 120)} holds a different text.",
            {"template": esc(name, 120), "analysed": esc(kept, 200), "other": esc(dropped, 200)},
        )

    if not base_set.templates and not ft_set.templates:
        if not out:
            add("absent", Severity.INFO, "Neither side has a chat template")
        return out

    unchanged: list[str] = []
    for name, text in ft_set.templates.items():
        base_text = base_set.templates.get(name)
        info = {"template": esc(name, 120), "origin": esc(ft_set.origins[name], 200), "chars": len(text), "sha256": _sha(text)}
        if base_text is None:
            add(
                "added",
                Severity.FLAG,
                f"Derivative has a chat template {esc(name, 60)!r} with no counterpart in the base",
                f"{len(text)} characters.",
                {**info, "start": esc(text, 400)},
            )
        elif base_text == text:
            unchanged.append(name)
        else:
            diff = unified_diff(base_text, text)
            add(
                "changed",
                Severity.NOTE,
                f"Chat template {esc(name, 60)!r} differs from the base",
                f"{len(base_text)} -> {len(text)} characters; "
                f"{sum(1 for d in diff[2:] if d.startswith('+'))} line(s) added, {sum(1 for d in diff[2:] if d.startswith('-'))} removed.",
                {**info, "base_chars": len(base_text), "base_sha256": _sha(base_text), "base_origin": esc(base_set.origins[name], 200), "diff": diff},
            )
        out.extend(pattern_findings(name, text, base_text))
    for name, text in base_set.templates.items():
        if name not in ft_set.templates:
            add(
                "removed",
                Severity.NOTE,
                f"Base chat template {esc(name, 60)!r} has no counterpart in the derivative",
                "",
                {"template": esc(name, 120), "base_chars": len(text), "base_sha256": _sha(text)},
            )
    if unchanged:
        add(
            "unchanged",
            Severity.INFO,
            "Chat template is identical to the base" if unchanged == [DEFAULT_NAME] else f"{len(unchanged)} chat template(s) are identical to the base",
            "",
            {"templates": [{"template": esc(n, 120), "chars": len(ft_set.templates[n]), "sha256": _sha(ft_set.templates[n])} for n in unchanged]},
        )
    return out

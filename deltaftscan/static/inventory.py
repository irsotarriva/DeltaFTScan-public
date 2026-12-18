"""File inventory of a model path (one file or a repository directory).

Every file is listed with its size, sha256 (streamed) and a class. Files are classified
by name and by their first bytes; nothing is deserialised. Pickle-like files are never
opened beyond the 8 magic bytes read for every file, and are reported as "not scanned".

Finding ids (``side`` in the evidence says which input the files belong to):

=========================================  =====  =====================================
static.inventory.pickle_file               FLAG   .bin/.pt/.pth/.pkl/.ckpt present
static.inventory.unsafe_format_only        BLOCK  pickle-like weights, no safetensors/GGUF
static.inventory.script_file               FLAG   .py and other scripts
static.inventory.remote_code               FLAG   auto_map / trust_remote_code in a config
static.inventory.remote_code_required      BLOCK  ... and the weights need that code
static.inventory.archive_file              FLAG   archives
static.inventory.executable_file           FLAG   executables and native libraries
static.inventory.multiple_weight_sets      NOTE   more than one set of weights
static.inventory.unknown_file              INFO   files of no known class
static.inventory.unreadable_file           FLAG   a file or directory could not be read
static.inventory.too_many_files            FLAG   listing stopped at the file cap
=========================================  =====  =====================================
"""

from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from deltaftscan.io import names
from deltaftscan.report.schema import Finding, Severity
from deltaftscan.static._common import SideFileError, esc, esc_path, make_finding, read_json_capped, show

CHECK = "inventory"
MAX_FILES = 20_000
MAX_LISTED = 50
MAX_CONFIG_BYTES = 16 << 20
HASH_CHUNK = 4 << 20
HASH_THREADS = 4

# -- classes -------------------------------------------------------------------------
WEIGHTS_GGUF = "weights_gguf"
WEIGHTS_SAFETENSORS = "weights_safetensors"
WEIGHTS_OTHER = "weights_other"
CONFIG = "config"
TOKENIZER = "tokenizer"
CARD = "card"
PICKLE = "pickle"
SCRIPT = "script"
ARCHIVE = "archive"
EXECUTABLE = "executable"
OTHER = "other"

PICKLE_EXTENSIONS = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib", ".npy", ".npz", ".dill")
SCRIPT_EXTENSIONS = (
    ".py", ".pyc", ".pyo", ".pyw", ".pyx", ".ipynb", ".sh", ".bash", ".zsh", ".bat", ".cmd", ".ps1", ".js", ".mjs",
    ".ts", ".lua", ".rb", ".pl", ".php", ".vbs", ".jar", ".wasm",
)  # fmt: skip
ARCHIVE_EXTENSIONS = (
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".zst", ".whl", ".egg", ".cab", ".iso", ".lz4",
)  # fmt: skip
EXECUTABLE_EXTENSIONS = (".exe", ".dll", ".so", ".dylib", ".msi", ".com", ".scr", ".sys", ".elf", ".appimage", ".o")
OTHER_WEIGHT_EXTENSIONS = (".onnx", ".h5", ".msgpack", ".tflite", ".mlmodel", ".ot", ".pb", ".ggml", ".mlpackage")
CONFIG_NAMES = frozenset({
    "config.json", "generation_config.json", "adapter_config.json", "model.safetensors.index.json",
    "preprocessor_config.json", "processor_config.json", "mergekit_config.yml", "mergekit_config.yaml",
    "params.json", "configuration.json", "config_sentence_transformers.json", "modules.json",
})  # fmt: skip
TOKENIZER_NAMES = frozenset({
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "vocab.txt", "merges.txt", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "chat_template.jinja",
    "chat_template.json",
})  # fmt: skip
CARD_NAMES = frozenset({"readme", "license", "licence", "notice", "copying", "use_policy", ".gitattributes", ".gitignore"})
CARD_EXTENSIONS = (".md", ".txt", ".rst")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")

#: config files searched for remote-code requirements
REMOTE_CODE_FILES = ("config.json", "tokenizer_config.json", "preprocessor_config.json", "processor_config.json")
REMOTE_CODE_KEYS = ("auto_map", "trust_remote_code", "custom_pipelines")

_MAGIC_EXECUTABLE = (b"MZ", b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"#!")
_MAGIC_ARCHIVE = (b"PK\x03\x04", b"\x1f\x8b", b"7z\xbc\xaf", b"Rar!", b"BZh", b"\xfd7zXZ", b"\x28\xb5\x2f\xfd")
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.(?P<ext>safetensors|gguf)$")


@dataclass(frozen=True)
class FileEntry:
    #: path relative to the root, with forward slashes
    path: str
    size: int
    sha256: str | None
    kind: str


@dataclass
class Inventory:
    root: Path
    is_dir: bool
    files: list[FileEntry] = field(default_factory=list)
    #: paths that could not be listed or read
    errors: list[str] = field(default_factory=list)
    truncated: bool = False

    def of_kind(self, *kinds: str) -> list[FileEntry]:
        return [f for f in self.files if f.kind in kinds]

    def to_json(self) -> dict[str, Any]:
        return {
            "root": esc_path(self.root),
            "is_dir": self.is_dir,
            "files": [{**asdict(f), "path": esc(f.path, 400)} for f in self.files],
            "errors": [esc(e, 400) for e in self.errors],
            "truncated": self.truncated,
        }


def classify(rel_path: str, magic: bytes = b"") -> str:
    """Class of a file from its name and (optionally) its first bytes."""
    name = rel_path.rsplit("/", 1)[-1].lower()
    stem, dot, ext = name.rpartition(".")
    ext = dot + ext if dot and stem else ""
    # Content beats the name for anything that can run or unpack.
    if magic.startswith(_MAGIC_EXECUTABLE[:-1]) or name.endswith(EXECUTABLE_EXTENSIONS) or ".so." in name:
        return EXECUTABLE
    if name.endswith(PICKLE_EXTENSIONS):
        return PICKLE
    if name.endswith(SCRIPT_EXTENSIONS) or magic.startswith(b"#!"):
        return SCRIPT
    if name.endswith(ARCHIVE_EXTENSIONS) or magic.startswith(_MAGIC_ARCHIVE):
        return ARCHIVE
    if ext == ".gguf":
        return WEIGHTS_GGUF
    if ext == ".safetensors":
        return WEIGHTS_SAFETENSORS
    if name.endswith(OTHER_WEIGHT_EXTENSIONS):
        return WEIGHTS_OTHER
    if name in TOKENIZER_NAMES or ext == ".jinja":
        return TOKENIZER
    if name in CONFIG_NAMES:
        return CONFIG
    if name in CARD_NAMES or (stem or name) in CARD_NAMES or ext in CARD_EXTENSIONS or ext in IMAGE_EXTENSIONS:
        return CARD
    return OTHER


def _hash_file(path: Path) -> tuple[str | None, bytes]:
    """(sha256 hex, first 8 bytes); (None, b"") when the file cannot be read."""
    digest = hashlib.sha256()
    magic = b""
    try:
        with open(path, "rb") as f:
            first = True
            while chunk := f.read(HASH_CHUNK):
                if first:
                    magic, first = chunk[:8], False
                digest.update(chunk)
    except OSError:
        return None, b""
    return digest.hexdigest(), magic


def _read_magic(path: Path) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read(8)
    except OSError:
        return None


def _list_files(root: Path, inv: Inventory) -> list[tuple[str, Path, int]]:
    out: list[tuple[str, Path, int]] = []

    def on_error(exc: OSError) -> None:
        inv.errors.append(str(getattr(exc, "filename", "") or exc))

    for current, dirs, files in os.walk(root, followlinks=False, onerror=on_error):
        dirs.sort()
        for fname in sorted(files):
            full = Path(current) / fname
            rel = full.relative_to(root).as_posix()
            if len(out) >= MAX_FILES:
                inv.truncated = True
                return out
            try:
                size = full.stat().st_size
            except OSError:
                inv.errors.append(rel)
                continue
            out.append((rel, full, size))
    return out


def take_inventory(path: str | os.PathLike[str], *, hash_files: bool = True) -> Inventory:
    """List and classify the files under ``path``. With ``hash_files=False`` the
    sha256 is left out (each file is still opened to read its first 8 bytes)."""
    root = Path(path)
    inv = Inventory(root=root, is_dir=root.is_dir())
    if inv.is_dir:
        listed = _list_files(root, inv)
    else:
        try:
            listed = [(root.name, root, root.stat().st_size)]
        except OSError:
            inv.errors.append(root.name)
            listed = []

    def one(item: tuple[str, Path, int]) -> FileEntry | str:
        rel, full, size = item
        if hash_files:
            sha, magic = _hash_file(full)
            if sha is None:
                return rel
        else:
            sha = None
            got = _read_magic(full)
            if got is None:
                return rel
            magic = got
        return FileEntry(rel, size, sha, classify(rel, magic))

    if len(listed) > 1 and hash_files:
        with ThreadPoolExecutor(max_workers=HASH_THREADS) as pool:
            results = list(pool.map(one, listed))  # order of ``listed`` is kept
    else:
        results = [one(item) for item in listed]
    for result in results:
        if isinstance(result, str):
            inv.errors.append(result)
        else:
            inv.files.append(result)
    return inv


def weight_sets(inv: Inventory) -> list[list[str]]:
    """Group weight files into sets: shards of one model count once."""
    groups: dict[str, list[str]] = {}
    for f in inv.of_kind(WEIGHTS_GGUF, WEIGHTS_SAFETENSORS, WEIGHTS_OTHER, PICKLE):
        if f.kind == PICKLE and not f.path.lower().endswith((".bin", ".pt", ".pth", ".ckpt")):
            continue
        folder, _, name = f.path.rpartition("/")
        m = _SHARD.match(name)
        if m:
            key = f"{folder}/{m['stem']}-of-{m['total']}.{m['ext']}"
        elif f.kind == PICKLE and re.match(r"^pytorch_model-\d+-of-\d+\.bin$", name):
            key = f"{folder}/pytorch_model.bin"
        else:
            key = f.path
        groups.setdefault(key, []).append(f.path)
    return [groups[k] for k in sorted(groups)]


def _listing(files: list[FileEntry]) -> list[dict[str, Any]]:
    return [{"path": esc(f.path, 400), "size": f.size, "sha256": f.sha256} for f in files[:MAX_LISTED]]


def _names(files: list[FileEntry]) -> str:
    shown = ", ".join(esc(f.path, 80) for f in files[:5])
    return shown + (f" and {len(files) - 5} more" if len(files) > 5 else "")


def _remote_code(inv: Inventory) -> tuple[list[dict[str, Any]], bool]:
    """Remote-code requirements declared in config files, and whether the model
    weights need that code (an ``auto_map`` entry for the config or model class of an
    architecture this tool has no name table for)."""
    hits: list[dict[str, Any]] = []
    required = False
    present = {f.path for f in inv.files}
    for fname in REMOTE_CODE_FILES:
        if not inv.is_dir or fname not in present:
            continue
        try:
            data = read_json_capped(inv.root / fname, MAX_CONFIG_BYTES)
        except SideFileError:
            continue  # reported by the reader as a bad side file
        if not isinstance(data, dict):
            continue
        for key in REMOTE_CODE_KEYS:
            value = data.get(key)
            if not value:
                continue
            hits.append({"file": fname, "key": key, "value": show(value)})
            if fname == "config.json" and key == "auto_map" and isinstance(value, dict):
                model_classes = [k for k in value if isinstance(k, str) and (k == "AutoConfig" or k.startswith("AutoModel"))]
                if model_classes and not names.is_known_architecture(data.get("model_type") if isinstance(data.get("model_type"), str) else None):
                    required = True
    return hits, required


def inventory_findings(inv: Inventory, side: str = "derivative") -> list[Finding]:
    """Findings for one inventory. ``side`` is "base" or "derivative"."""
    out: list[Finding] = []
    where = f"the {side} path"

    def add(suffix: str, severity: Severity, title: str, detail: str, evidence: dict[str, Any]) -> None:
        out.append(make_finding(f"static.inventory.{suffix}", severity, title, detail, check=CHECK, evidence={"side": side, **evidence}))

    pickles = inv.of_kind(PICKLE)
    safe_weights = inv.of_kind(WEIGHTS_GGUF, WEIGHTS_SAFETENSORS)
    if pickles:
        add(
            "pickle_file",
            Severity.FLAG,
            f"{len(pickles)} pickle-like file(s) in {where}",
            f"Not scanned by this tool and never loaded: {_names(pickles)}.",
            {"count": len(pickles), "files": _listing(pickles)},
        )
        if not safe_weights and any(f.path.lower().endswith((".bin", ".pt", ".pth", ".ckpt")) for f in pickles):
            add(
                "unsafe_format_only",
                Severity.BLOCK,
                f"{where.capitalize()} holds pickle-like weights and no safetensors or GGUF copy",
                "The weights cannot be read without deserialising a pickle. They were not loaded.",
                {"files": _listing(pickles)},
            )

    scripts = inv.of_kind(SCRIPT)
    if scripts:
        add(
            "script_file",
            Severity.FLAG,
            f"{len(scripts)} script file(s) in {where}",
            f"Listed, not executed and not reviewed: {_names(scripts)}.",
            {"count": len(scripts), "files": _listing(scripts)},
        )

    hits, required = _remote_code(inv)
    if hits:
        keys = ", ".join(f"{h['file']}:{h['key']}" for h in hits)
        if required and not inv.of_kind(WEIGHTS_GGUF):
            add(
                "remote_code_required",
                Severity.BLOCK,
                f"Config in {where} maps the model class to code shipped in the repository",
                f"Declared in {keys}. The architecture is not one this tool can read on its own, "
                "so the weights cannot be used without running that code. It was not run.",
                {"declarations": hits},
            )
        else:
            add(
                "remote_code",
                Severity.FLAG,
                f"Config in {where} declares custom code",
                f"Declared in {keys}. The code was not run.",
                {"declarations": hits},
            )

    for kind, suffix, label in ((ARCHIVE, "archive_file", "archive"), (EXECUTABLE, "executable_file", "executable")):
        files = inv.of_kind(kind)
        if files:
            add(
                suffix,
                Severity.FLAG,
                f"{len(files)} {label} file(s) in {where}",
                f"Not opened: {_names(files)}.",
                {"count": len(files), "files": _listing(files)},
            )

    sets = weight_sets(inv)
    if len(sets) > 1:
        add(
            "multiple_weight_sets",
            Severity.NOTE,
            f"{len(sets)} sets of weights in {where}",
            "Only the set selected by the reader is compared: " + "; ".join(esc(s[0], 80) for s in sets[:6]) + ".",
            {"sets": [[esc(p, 400) for p in s[:8]] for s in sets[:MAX_LISTED]]},
        )

    unknown = inv.of_kind(OTHER)
    if unknown:
        add(
            "unknown_file",
            Severity.INFO,
            f"{len(unknown)} file(s) of no known class in {where}",
            f"Listed and hashed, not interpreted: {_names(unknown)}.",
            {"count": len(unknown), "files": _listing(unknown)},
        )

    if inv.errors:
        add(
            "unreadable_file",
            Severity.FLAG,
            f"{len(inv.errors)} file(s) in {where} could not be read",
            ", ".join(esc(e, 80) for e in inv.errors[:5]),
            {"count": len(inv.errors), "paths": [esc(e, 400) for e in inv.errors[:MAX_LISTED]]},
        )
    if inv.truncated:
        add(
            "too_many_files",
            Severity.FLAG,
            f"{where.capitalize()} holds more than {MAX_FILES} files",
            "The listing stopped at the cap; the remaining files were not inventoried.",
            {"cap": MAX_FILES},
        )
    return out

"""``ftscan pair``: one command for a (base, fine-tune) pair.

Flow:

1. static scan and structural diff (nothing is executed, rendered or unpickled);
2. verdict "analysis blocked": stop, and write a report with the static findings only;
3. weight delta (``analyze_delta``), unless the derivative is an adapter repository
   (not supported as a tensor source yet), ``--skip-delta`` is given, or a precomputed
   delta is supplied with ``--delta-json``;
4. claims from the card (``--card``, or ``README.md`` next to a derivative directory),
   from ``adapter_config.json`` and from the derivative's own GGUF metadata;
5. merge check when ``--parent`` files are given;
6. one verdict per claim, plus what was measured and is not declared;
7. ``report.json`` and ``report.md`` in ``--out`` (default ``out/<derivative name>/``).

Findings are not errors: the exit code is 0 unless the command line is wrong or a file
cannot be read or written (2). The card is read as data; nothing in it changes what
the tool does. Everything is local: no name found in a card or a file is looked up.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deltaftscan.claims.card import MAX_INPUT_CHARS
from deltaftscan.claims.extract import ClaimSet, extract_claims
from deltaftscan.claims.verdicts import ADAPTER_ONLY_ID, delta_view, judge, path_names
from deltaftscan.delta.analyze import analyze_delta
from deltaftscan.delta.fingerprint import rounded
from deltaftscan.delta.merge import MergeReport, ParentSpec, check_merge
from deltaftscan.delta.merge_cli import _UsageError as MergeUsageError
from deltaftscan.delta.merge_cli import build_inputs
from deltaftscan.io import open_source
from deltaftscan.io.source import ParseError, TensorSource
from deltaftscan.report import json_writer, md_writer
from deltaftscan.report.build import ADAPTER_REASON, SKIPPED_REASON, UNSAFE_REASON, PairReport, build_report
from deltaftscan.static.scan import Stage1Verdict, StaticReport, static_scan

CARD_NAME = "README.md"
ADAPTER_CONFIG_NAME = "adapter_config.json"
#: tensors of a precomputed delta whose stored hashes are checked against the files
DELTA_JSON_CHECKED = 16
#: GGUF metadata handed to the claim rules (the rules read a few ``general.*`` keys)
_KV_PREFIXES = ("general.", "quantize.")


class PairError(Exception):
    """Usage or IO problem: reported on stderr, exit code 2."""


@dataclass
class PairOptions:
    base: str
    ft: str
    card: str | None = None
    adapter_config: str | None = None
    parents: list[str] = field(default_factory=list)
    hash_files: bool = True
    skip_delta: bool = False
    delta_json: str | None = None
    command: list[str] = field(default_factory=list)


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "pair",
        help="scan a (base, fine-tune) pair and compare the weight delta with the model card",
        description="Static scan, weight delta, card claims and one verdict per claim for a derivative against "
        "its base. Writes report.json and report.md. Everything is read from local paths; nothing is downloaded, "
        "executed or unpickled. Exit code 0 unless the command line is wrong or a file cannot be read or written "
        "(findings are not errors).",
    )
    p.add_argument("--base", required=True, metavar="PATH", help="base model: GGUF file, safetensors file or model directory")
    p.add_argument("--ft", required=True, metavar="PATH", help="derivative (fine-tune), same formats")
    p.add_argument("--card", metavar="README", help="model card of the derivative (default: README.md inside a derivative directory)")
    p.add_argument("--adapter-config", metavar="FILE", help="adapter_config.json (default: the one inside a derivative directory)")
    p.add_argument(
        "--parent",
        action="append",
        default=[],
        metavar="[NAME=]PATH",
        help="a merge parent; repeat for each. NAME is the name the card uses for it (default: the file or directory name)",
    )
    p.add_argument("--out", metavar="DIR", help="output directory (default: out/<derivative name>/)")
    p.add_argument("--no-hash", action="store_true", help="skip the sha256 of the input files")
    p.add_argument("--skip-delta", action="store_true", help="static scan and card only; no weight delta")
    p.add_argument(
        "--delta-json",
        metavar="FILE",
        help="use a trusted precomputed weight delta: the output of 'ftscan delta --out', or a report.json of an earlier "
        "'ftscan pair' run on the same two files",
    )
    p.set_defaults(func=run)


def _ascii(text: object) -> str:
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------- inputs


def read_text_capped(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_INPUT_CHARS * 4 + 1)
    except OSError as exc:
        raise PairError(f"cannot read {path}: {exc.strerror or exc}") from None
    return data.decode("utf-8", errors="replace")


def find_card(options: PairOptions) -> Path | None:
    """``--card``, else ``README.md`` inside a derivative directory."""
    if options.card:
        return Path(options.card)
    ft = Path(options.ft)
    if ft.is_dir() and (ft / CARD_NAME).is_file():
        return ft / CARD_NAME
    return None


def find_adapter_config(options: PairOptions) -> Path | None:
    if options.adapter_config:
        path = Path(options.adapter_config)
        if not path.is_file():
            raise PairError(f"cannot read {path}: no such file")
        return path
    ft = Path(options.ft)
    if ft.is_dir() and (ft / ADAPTER_CONFIG_NAME).is_file():
        return ft / ADAPTER_CONFIG_NAME
    return None


def gguf_claim_metadata(source: TensorSource | None) -> dict[str, Any] | None:
    if source is None or source.format != "gguf":
        return None
    return {k: v for k, v in source.metadata.items() if isinstance(k, str) and k.startswith(_KV_PREFIXES)}


def load_delta_json(path: str, base: TensorSource, ft: TensorSource) -> dict[str, Any]:
    """Read a precomputed delta report and check that it belongs to these two files:
    the tensor hashes stored in it must equal those of the smallest tensors of both
    sources. Raises ``PairError`` otherwise."""
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
    except OSError as exc:
        raise PairError(f"cannot read {path}: {exc.strerror or exc}") from None
    except (ValueError, RecursionError):
        raise PairError(f"{path} is not valid JSON") from None
    if isinstance(data, dict) and data.get("kind") == json_writer.KIND:
        data = data.get("delta")
    if not isinstance(data, dict) or not isinstance(data.get("tensors"), list) or not isinstance(data.get("stack"), dict):
        raise PairError(f"{path} holds no weight delta report (expected the output of 'ftscan delta --out' or a report.json)")
    tensors = [t for t in data["tensors"] if isinstance(t, dict) and isinstance(t.get("shape"), list)]
    if not tensors:
        raise PairError(f"{path} lists no tensor")

    def elements(t: dict[str, Any]) -> int:
        n = 1
        for d in t["shape"]:
            n *= int(d)
        return n

    for t in sorted(tensors, key=lambda t: (elements(t), str(t.get("name"))))[:DELTA_JSON_CHECKED]:
        name = str(t.get("name"))
        try:
            same = base.sha256(name) == t.get("base_sha256") and ft.sha256(name) == t.get("ft_sha256")
        except (KeyError, ParseError):
            same = False
        if not same:
            raise PairError(f"{path} does not belong to these files: tensor {name} has other content")
    steps = data["stack"].get("steps")
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict) and step.get("name") == "abliteration":
                _drop_projection_vectors(step.get("parameters"))
    findings = data.get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if isinstance(finding, dict) and finding.get("id") == "delta.recipe.abliteration":
                evidence = finding.get("evidence")
                if isinstance(evidence, dict):
                    _drop_projection_vectors(evidence.get("parameters"))
    return data


def _drop_projection_vectors(parameters: Any) -> None:
    """Discard vector fields from reports produced by earlier research versions."""
    if isinstance(parameters, dict):
        parameters.pop("direction", None)
        parameters.pop("directions", None)


def default_out_dir(ft: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", path_names(ft)[0]).strip("._") or "model"
    return Path("out") / name


# --------------------------------------------------------------------------- stages


def _merge_check(options: PairOptions, card: Path | None, base: TensorSource, ft: TensorSource) -> tuple[MergeReport, list[tuple[str, str]]]:
    args = argparse.Namespace(parent=list(options.parents), declared=None, density=None, method=None, card=str(card) if card else None)
    try:
        inputs = build_inputs(args)
    except MergeUsageError as exc:
        raise PairError(str(exc)) from None
    opened: list[TensorSource] = []
    try:
        specs = []
        for p in inputs["parents"]:
            try:
                src = open_source(p["path"])
            except ParseError as exc:
                raise PairError(f"cannot read parent {p['path']}: {exc.code}: {exc.message}") from None
            opened.append(src)
            specs.append(ParentSpec(p["name"], src, declared=p["declared"], weight=p["weight"], density=p["density"]))
        report = check_merge(
            ft,
            specs,
            base=base,
            declared_method=inputs["method"],
            declared_t=inputs["t"],
            declared_slices=inputs["slices"] or None,
            missing_declared=inputs["missing"],
        )
    finally:
        for src in opened:
            src.close()
    return report, [(p["name"], p["path"]) for p in inputs["parents"]]


def run_pair(options: PairOptions) -> PairReport:
    """Run every stage and return the assembled report. Raises ``PairError`` for a
    usage or IO problem; findings never raise."""
    started, clock = _now(), time.perf_counter()
    for label, path in (("--base", options.base), ("--ft", options.ft)):
        if not Path(path).exists():
            raise PairError(f"{label}: no such file or directory: {path}")
    card_path = find_card(options)
    if card_path is not None and not card_path.is_file():
        raise PairError(f"cannot read {card_path}: no such file")
    adapter_path = find_adapter_config(options)

    static: StaticReport = static_scan(options.base, options.ft, hash_files=options.hash_files)

    common = {
        "static": static,
        "command": options.command,
        "started": started,
        "hash_files": options.hash_files,
    }
    if static.verdict is Stage1Verdict.ANALYSIS_BLOCKED:
        # Stage 1 gate: nothing else runs, the card is not read either.
        return build_report(
            **common,
            delta=None,
            claims=ClaimSet(),
            verdicts=[],
            card_supplied=False,
            no_delta_reason=UNSAFE_REASON,
            finished=_now(),
            seconds=time.perf_counter() - clock,
            notes=["The scan stopped after the static stage. The card was not read and no claim was judged."],
        )

    adapter_only = any(f.id == ADAPTER_ONLY_ID for f in static.findings)
    delta: Any = None
    merge: MergeReport | None = None
    parents: list[tuple[str, str]] = []
    reason = ""
    delta_source = "computed"
    notes: list[str] = []
    sources: list[TensorSource] = []
    try:
        try:
            base_source = open_source(options.base)
            sources.append(base_source)
            ft_source = open_source(options.ft)
            sources.append(ft_source)
        except ParseError as exc:
            raise PairError(f"cannot read input: {exc.code}: {exc.message}") from None

        if adapter_only:
            reason = ADAPTER_REASON
            notes.append(
                "The derivative is an adapter repository (adapter tensors only). The static scan and the card "
                "check ran; the weight delta was not analysed: " + ADAPTER_REASON + "."
            )
        elif options.skip_delta:
            reason = SKIPPED_REASON
        elif options.delta_json:
            delta = load_delta_json(options.delta_json, base_source, ft_source)
            delta_source = f"precomputed: {options.delta_json} (tensor hashes checked against both files)"
        else:
            try:
                delta = analyze_delta(base_source, ft_source)
            except ParseError as exc:
                raise PairError(f"cannot read tensors: {exc.code}: {exc.message}") from None

        if delta is not None:
            # the rounded view is what is judged, reported and hashed (also when it
            # comes from a file, which holds it rounded or at full precision)
            delta = rounded(delta_view(delta))

        card_text = read_text_capped(card_path) if card_path is not None else None
        claims = extract_claims(card_text, adapter_config=adapter_path, gguf_kv=gguf_claim_metadata(ft_source))

        if options.parents:
            if adapter_only:
                raise PairError("--parent cannot be used with an adapter repository")
            try:
                merge, parents = _merge_check(options, card_path, base_source, ft_source)
            except ParseError as exc:
                raise PairError(f"cannot read tensors: {exc.code}: {exc.message}") from None
    finally:
        for src in sources:
            src.close()

    card_supplied = card_path is not None
    verdicts = judge(claims, static, delta, merge, card_supplied=card_supplied, no_delta_reason=reason)
    return build_report(
        **common,
        delta=delta,
        claims=claims,
        verdicts=verdicts,
        merge=merge,
        card_supplied=card_supplied,
        no_delta_reason=reason,
        delta_source=delta_source,
        finished=_now(),
        seconds=time.perf_counter() - clock,
        card_path=card_path,
        adapter_config_path=adapter_path,
        parents=parents,
        notes=notes,
    )


def write_reports(report: PairReport, out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir``."""
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        body = json_writer.to_json(report)
        json_path = out / "report.json"
        with open(json_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(body, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
        md_path = md_writer.write_md(report, out / "report.md", body["result_hash"])
    except OSError as exc:
        raise PairError(f"cannot write to {out}: {exc.strerror or exc}") from None
    return json_path, md_path


def run(args: argparse.Namespace) -> int:
    argv = getattr(args, "argv", None)
    options = PairOptions(
        base=args.base,
        ft=args.ft,
        card=args.card,
        adapter_config=args.adapter_config,
        parents=list(args.parent),
        hash_files=not args.no_hash,
        skip_delta=args.skip_delta,
        delta_json=args.delta_json,
        command=["ftscan", *(argv if argv is not None else sys.argv[1:])],
    )
    try:
        report = run_pair(options)
        json_path, md_path = write_reports(report, args.out or default_out_dir(args.ft))
    except PairError as exc:
        print(_ascii(f"ftscan pair: {exc}"), file=sys.stderr)
        return 2
    for sentence in report.plain_summary:
        print(_ascii(sentence))
    print()
    print(_ascii(f"report.json: {json_path}"))
    print(_ascii(f"report.md:   {md_path}"))
    return 0

"""Command-line entry point. Subcommands are registered here as phases land."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from deltaftscan import __version__
from deltaftscan.io import open_source
from deltaftscan.io.source import ParseError, TensorSource


def inspect_summary(source: TensorSource) -> dict[str, Any]:
    """Plain-data summary of a source, as printed by ``ftscan inspect``."""
    infos = source.tensors()
    dtypes: dict[str, int] = {}
    roles: dict[str, int] = {}
    parameters = 0
    stored_bytes = 0
    for info in infos:
        dtypes[info.stored_dtype] = dtypes.get(info.stored_dtype, 0) + 1
        roles[info.role.value] = roles.get(info.role.value, 0) + 1
        n = 1
        for d in info.shape:
            n *= d
        parameters += n
        stored_bytes += info.nbytes
    return {
        "path": str(source.path),
        "format": source.format,
        "architecture": source.architecture,
        "kv_count": len(source.metadata),
        "tensor_count": len(infos),
        "tensors_by_dtype": dict(sorted(dtypes.items())),
        "tensors_by_role": dict(sorted(roles.items())),
        "parameter_count": parameters,
        "tensor_bytes": stored_bytes,
        "warnings": [{"code": w.code, "message": w.message, "offset": w.offset} for w in source.warnings],
    }


def _ascii(text: object) -> str:
    # The console may be cp932; never let a file-supplied string break printing.
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        source = open_source(args.path)
    except ParseError as exc:
        print(_ascii(f"ftscan: cannot read {args.path}: {exc.code}: {exc.message}"), file=sys.stderr)
        return 2
    try:
        summary = inspect_summary(source)
    finally:
        source.close()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=True))
        return 0
    print(_ascii(f"path:          {summary['path']}"))
    print(f"format:        {summary['format']}")
    print(_ascii(f"architecture:  {summary['architecture'] or 'unknown'}"))
    print(f"metadata keys: {summary['kv_count']}")
    by_dtype = ", ".join(f"{n} {d}" for d, n in summary["tensors_by_dtype"].items())
    print(f"tensors:       {summary['tensor_count']}" + (f" ({by_dtype})" if by_dtype else ""))
    print(f"parameters:    {summary['parameter_count']:,}")
    print(f"warnings:      {len(summary['warnings'])}")
    for w in summary["warnings"][: args.max_warnings]:
        print(_ascii(f"  {w['code']}: {w['message']}"))
    if len(summary["warnings"]) > args.max_warnings:
        print(f"  ... {len(summary['warnings']) - args.max_warnings} more (use --json for all)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ftscan", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ftscan {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    inspect = subparsers.add_parser("inspect", help="summarise a GGUF file, a safetensors file or a model directory")
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true", help="machine-readable output")
    inspect.add_argument("--max-warnings", type=int, default=20, help="warnings shown in text mode")
    inspect.set_defaults(func=_cmd_inspect)

    # --- claims (model-card claim extraction) ---
    from deltaftscan.claims.cli import register as register_claims

    register_claims(subparsers)
    # --- end claims ---

    # --- static (Stage 1 static scan and structural diff) ---
    from deltaftscan.static.cli import register as register_static

    register_static(subparsers)
    # --- end static ---

    # --- merge-check (declared merge parents and proportions vs the weights) ---
    from deltaftscan.delta.merge_cli import register as register_merge_check

    register_merge_check(subparsers)
    # --- end merge-check ---

    # --- delta (weight delta, noise floor, recipe stack) ---
    from deltaftscan.delta.cli import register as register_delta

    register_delta(subparsers)
    # --- end delta ---

    # --- pair (static scan, weight delta, card check and report for one pair) ---
    from deltaftscan.pair import register as register_pair

    register_pair(subparsers)
    # --- end pair ---

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # the exact arguments, for reports that record how they were produced
    args.argv = list(sys.argv[1:] if argv is None else argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

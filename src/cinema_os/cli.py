"""Command-line interface for CINEMA OS."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from cinema_os import __version__
from cinema_os.inspect import inspect_media


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cinema-os",
        description="Experimental local tools for filmmaker-centric workflows.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect",
        help="Report basic metadata for one local image or video file.",
    )
    inspect_parser.add_argument("path", help="Path to a local media file.")
    inspect_parser.add_argument(
        "--hash",
        action="store_true",
        help="Calculate a SHA-256 digest (reads the entire file).",
    )
    inspect_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level (default: 2).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.indent < 0:
        parser.error("--indent must be zero or greater")

    if args.command == "inspect":
        try:
            result = inspect_media(args.path, include_hash=args.hash)
        except (FileNotFoundError, ValueError, PermissionError) as exc:
            print(f"cinema-os: error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=args.indent, ensure_ascii=False))
        return 0

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

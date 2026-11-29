"""Command-line interface for CINEMA OS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from cinema_os import __version__
from cinema_os.inspect import inspect_media


def _write_json(data: dict, output: str | None, indent: int) -> None:
    rendered = json.dumps(data, indent=indent, ensure_ascii=False)
    if output:
        target = Path(output).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {target.resolve()}")
    else:
        print(rendered)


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
    inspect_parser.add_argument("--hash", action="store_true", help="Calculate a SHA-256 digest.")
    inspect_parser.add_argument("--indent", type=int, default=2)

    analyze_parser = commands.add_parser(
        "analyze",
        help="Run v0.2 shot, image-motion, composition, and lighting heuristics on a video.",
    )
    analyze_parser.add_argument("path", help="Path to a local video file.")
    analyze_parser.add_argument("--sample-rate", type=float, default=2.0,
                                help="Approximate analyzed frames per second (default: 2).")
    analyze_parser.add_argument("--scene-threshold", type=float, default=0.55,
                                help="Histogram distance cut threshold from 0 to 1 (default: 0.55).")
    analyze_parser.add_argument("--min-shot-seconds", type=float, default=1.0,
                                help="Minimum spacing between detected boundaries.")
    analyze_parser.add_argument("--max-width", type=int, default=640,
                                help="Analysis frame width cap (default: 640).")
    analyze_parser.add_argument("--output", help="Write JSON report to this path instead of stdout.")
    analyze_parser.add_argument("--indent", type=int, default=2)

    extract_parser = commands.add_parser(
        "extract-frames",
        help="Extract frames from a video at a fixed time interval.",
    )
    extract_parser.add_argument("path", help="Path to a local video file.")
    extract_parser.add_argument("--interval", type=float, default=2.0,
                                help="Seconds between extracted frames (default: 2).")
    extract_parser.add_argument("--output-dir", default="./cinema-frames",
                                help="Directory for extracted frame files.")
    extract_parser.add_argument("--max-width", type=int,
                                help="Optionally resize extracted frames to this maximum width.")
    extract_parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "indent") and args.indent < 0:
        parser.error("--indent must be zero or greater")

    if args.command == "inspect":
        try:
            result = inspect_media(args.path, include_hash=args.hash)
        except (FileNotFoundError, ValueError, PermissionError) as exc:
            print(f"cinema-os: error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=args.indent, ensure_ascii=False))
        return 0

    if args.command in {"analyze", "extract-frames"}:
        try:
            from cinema_os.vision import analyze_video, extract_frames
            if args.command == "analyze":
                if args.output and Path(args.output).expanduser().resolve() == Path(args.path).expanduser().resolve():
                    raise ValueError("The JSON report path must not overwrite the input video.")
                result = analyze_video(
                    args.path,
                    sample_rate=args.sample_rate,
                    scene_threshold=args.scene_threshold,
                    min_shot_seconds=args.min_shot_seconds,
                    max_analysis_width=args.max_width,
                )
                _write_json(result, args.output, args.indent)
            else:
                result = extract_frames(
                    args.path,
                    args.output_dir,
                    interval_seconds=args.interval,
                    max_width=args.max_width,
                )
                _write_json(result, None, args.indent)
            return 0
        except ImportError:
            print(
                'cinema-os: vision dependencies are missing. Run: '
                'python -m pip install -e ".[vision]"',
                file=sys.stderr,
            )
            return 2
        except (FileNotFoundError, ValueError, PermissionError, RuntimeError) as exc:
            print(f"cinema-os: error: {exc}", file=sys.stderr)
            return 2

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

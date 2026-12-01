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

    inspect_parser = commands.add_parser("inspect", help="Report basic metadata for one local file.")
    inspect_parser.add_argument("path", help="Path to a local media file.")
    inspect_parser.add_argument("--hash", action="store_true", help="Calculate a SHA-256 digest.")
    inspect_parser.add_argument("--indent", type=int, default=2)

    analyze_parser = commands.add_parser(
        "analyze",
        help="Run cinematic visual analysis on a local video.",
    )
    analyze_parser.add_argument("path", help="Path to a local video file.")
    analyze_parser.add_argument("--sample-rate", type=float, default=2.0,
                                help="Base vision samples per second (default: 2).")
    analyze_parser.add_argument("--scene-threshold", type=float, default=0.55,
                                help="Histogram cut threshold from 0 to 1 (default: 0.55).")
    analyze_parser.add_argument("--min-shot-seconds", type=float, default=1.0,
                                help="Minimum time between likely cut boundaries.")
    analyze_parser.add_argument("--max-width", type=int, default=640,
                                help="Analysis frame width cap (default: 640).")
    analyze_parser.add_argument("--output", help="Write JSON report to this path instead of stdout.")
    analyze_parser.add_argument("--indent", type=int, default=2)
    analyze_parser.add_argument(
        "--sequence-intelligence", action="store_true",
        help="Fuse detected shot intervals with enabled camera, object, and lighting observations.",
    )
    analyze_parser.add_argument(
        "--lighting-intelligence", action="store_true",
        help="Run a second pass for per-shot luminance and display-referred color profiles.",
    )
    analyze_parser.add_argument(
        "--lighting-sample-rate", type=float, default=None,
        help="Lighting/color samples per second (default: use --sample-rate).",
    )
    analyze_parser.add_argument(
        "--camera-intelligence", action="store_true",
        help="Estimate global camera-movement candidates using affine image motion.",
    )
    analyze_parser.add_argument(
        "--camera-sample-rate", type=float, default=2.0,
        help="Frames per second for camera-movement estimates (default: 2).",
    )
    analyze_parser.add_argument(
        "--detect-objects", action="store_true",
        help="Run optional local DETR object detection in a second video pass.",
    )
    analyze_parser.add_argument(
        "--detection-model", default="facebook/detr-resnet-50",
        help="Hugging Face object-detection model ID.",
    )
    analyze_parser.add_argument(
        "--detection-device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Object-detection device (default: auto).",
    )
    analyze_parser.add_argument(
        "--detection-threshold", type=float, default=0.5,
        help="Minimum object-detection confidence (default: 0.5).",
    )
    analyze_parser.add_argument(
        "--detection-sample-rate", type=float, default=0.5,
        help="Object-detection frames per second (default: 0.5, one frame every 2 seconds).",
    )
    analyze_parser.add_argument(
        "--local-model-only", action="store_true",
        help="Do not download model files; use only the local Hugging Face cache.",
    )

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
                if args.camera_intelligence:
                    from cinema_os.camera import analyze_camera_movement
                    result["camera_intelligence"] = analyze_camera_movement(
                        args.path,
                        sample_rate=args.camera_sample_rate,
                        max_analysis_width=args.max_width,
                    )
                if args.detect_objects:
                    from cinema_os.detection import analyze_video_objects
                    result["object_detection"] = analyze_video_objects(
                        args.path,
                        model_id=args.detection_model,
                        device=args.detection_device,
                        confidence_threshold=args.detection_threshold,
                        sample_rate=args.detection_sample_rate,
                        max_analysis_width=args.max_width,
                        local_files_only=args.local_model_only,
                        shots=result.get("shot_detection", {}).get("shots", []),
                    )
                if args.lighting_intelligence:
                    from cinema_os.lighting import analyze_lighting_color
                    result["lighting_intelligence"] = analyze_lighting_color(
                        args.path,
                        result.get("shot_detection", {}).get("shots", []),
                        sample_rate=(args.lighting_sample_rate if args.lighting_sample_rate is not None else args.sample_rate),
                        max_analysis_width=args.max_width,
                    )
                if args.sequence_intelligence:
                    from cinema_os.sequence import build_sequence_report
                    result["sequence_intelligence"] = build_sequence_report(
                        result,
                        camera_analysis=result.get("camera_intelligence"),
                        object_detection=result.get("object_detection"),
                        lighting_analysis=result.get("lighting_intelligence"),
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
                'cinema-os: required dependencies are missing. Install the appropriate extras: '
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

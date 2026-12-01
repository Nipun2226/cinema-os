"""Per-shot image luminance and color continuity measurements for CINEMA OS v0.6."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any
import math

from cinema_os.vision import (
    VideoAnalysisError,
    _resize_for_analysis,
    _vision_libs,
    color_metrics,
    lighting_metrics,
)


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _profile_shot(
    shot: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    numeric_fields = (
        "mean_luminance_0_255",
        "median_luminance_0_255",
        "std_luminance_0_255",
        "p05_luminance_0_255",
        "p95_luminance_0_255",
        "p95_minus_p05_range",
        "shadow_clipping_fraction",
        "highlight_clipping_fraction",
        "mean_saturation_0_255",
        "median_saturation_0_255",
        "high_saturation_pixel_fraction",
        "colorfulness_heuristic",
    )
    values: dict[str, list[float]] = {key: [] for key in numeric_fields}
    rgb_values = {"red": [], "green": [], "blue": []}
    exposure_counts: dict[str, int] = {}
    for sample in samples:
        for key in numeric_fields:
            value = _number(sample.get(key))
            if value is not None:
                values[key].append(value)
        rgb = sample.get("mean_rgb_channel_values_0_255", {})
        if isinstance(rgb, Mapping):
            for channel in rgb_values:
                value = _number(rgb.get(channel))
                if value is not None:
                    rgb_values[channel].append(value)
        hint = sample.get("exposure_hint")
        if isinstance(hint, str):
            exposure_counts[hint] = exposure_counts.get(hint, 0) + 1

    medians = {
        key: round(float(median(items)), 5) if items else None
        for key, items in values.items()
    }
    ranges = {
        key: round(max(items) - min(items), 5) if items else None
        for key, items in values.items()
        if key in (
            "mean_luminance_0_255",
            "mean_saturation_0_255",
            "colorfulness_heuristic",
        )
    }
    rgb_medians = {
        channel: round(float(median(items)), 5) if items else None
        for channel, items in rgb_values.items()
    }
    dominant_exposure_hint = None
    if exposure_counts:
        maximum = max(exposure_counts.values())
        dominant_exposure_hint = sorted(
            key for key, count in exposure_counts.items() if count == maximum
        )[0]

    return {
        "shot_number": shot.get("shot_number"),
        "start_seconds": shot.get("start_seconds"),
        "end_seconds": shot.get("end_seconds"),
        "sampled_frames": len(samples),
        "median_measurements": medians,
        "within_shot_sample_range": ranges,
        "median_rgb_channel_means_0_255": rgb_medians,
        "exposure_hint_sample_counts": dict(sorted(exposure_counts.items())),
        "dominant_exposure_hint": dominant_exposure_hint,
        "interpretation_limit": (
            "These are sampled, display-referred image statistics. They do not measure "
            "scene-referred exposure, lighting direction, illuminant color temperature, "
            "sensor dynamic range, or grading intent."
        ),
    }


def analyze_lighting_color(
    file_path: str | Path,
    shots: Sequence[Mapping[str, Any]],
    *,
    sample_rate: float = 2.0,
    max_analysis_width: int = 640,
) -> dict[str, Any]:
    """Sample a video and produce shot profiles plus adjacent-shot deltas."""
    cv2, _ = _vision_libs()
    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and greater than zero")
    if max_analysis_width < 96:
        raise ValueError("max_analysis_width must be at least 96 pixels")

    normalized_shots = []
    for index, shot in enumerate(shots):
        if not isinstance(shot, Mapping):
            raise ValueError(f"Shot at index {index} must be an object")
        start = _number(shot.get("start_seconds"))
        end = _number(shot.get("end_seconds"))
        if start is None or end is None or start < 0 or end < start:
            raise ValueError(f"Shot at index {index} has an invalid time interval")
        normalized_shots.append({
            "shot_number": shot.get("shot_number", index + 1),
            "start_seconds": start,
            "end_seconds": end,
        })

    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise VideoAnalysisError(f"OpenCV could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise VideoAnalysisError("Video metadata is incomplete (FPS or dimensions unavailable).")

    stride = max(1, int(round(fps / sample_rate)))
    actual_rate = fps / stride
    samples: list[dict[str, Any]] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                analyzed = _resize_for_analysis(frame, max_analysis_width)
                timestamp = frame_index / fps
                samples.append({
                    "frame_index": frame_index,
                    "timestamp_seconds": round(timestamp, 4),
                    **lighting_metrics(analyzed),
                    **color_metrics(analyzed),
                })
            frame_index += 1
    finally:
        capture.release()

    if not samples:
        raise VideoAnalysisError("No decodable video frames were found for lighting/color analysis.")

    profiles = []
    assignments = []
    for index, shot in enumerate(normalized_shots):
        start, end = shot["start_seconds"], shot["end_seconds"]
        is_last = index == len(normalized_shots) - 1
        selected = [
            sample for sample in samples
            if start <= sample["timestamp_seconds"] < end
            or (is_last and sample["timestamp_seconds"] == end)
        ]
        profiles.append(_profile_shot(shot, selected))
        assignments.append(selected)

    transitions = []
    for index in range(len(profiles) - 1):
        previous = profiles[index]["median_measurements"]
        current = profiles[index + 1]["median_measurements"]
        previous_rgb = profiles[index]["median_rgb_channel_means_0_255"]
        current_rgb = profiles[index + 1]["median_rgb_channel_means_0_255"]
        channel_delta = {}
        for channel in ("red", "green", "blue"):
            left, right = previous_rgb[channel], current_rgb[channel]
            channel_delta[channel] = (
                round(right - left, 5)
                if left is not None and right is not None else None
            )
        left_luma = previous["mean_luminance_0_255"]
        right_luma = current["mean_luminance_0_255"]
        left_sat = previous["mean_saturation_0_255"]
        right_sat = current["mean_saturation_0_255"]
        transitions.append({
            "from_shot_number": profiles[index]["shot_number"],
            "to_shot_number": profiles[index + 1]["shot_number"],
            "boundary_time_seconds": profiles[index]["end_seconds"],
            "mean_luminance_delta_0_255": (
                round(right_luma - left_luma, 5)
                if left_luma is not None and right_luma is not None else None
            ),
            "mean_saturation_delta_0_255": (
                round(right_sat - left_sat, 5)
                if left_sat is not None and right_sat is not None else None
            ),
            "rgb_channel_mean_deltas_0_255": channel_delta,
            "interpretation_limit": (
                "Shot-to-shot image-statistic changes can reflect lighting, scene content, "
                "camera exposure, white balance, encoding, or grading. They do not isolate "
                "a lighting or color-grading cause."
            ),
        })

    return {
        "schema_version": "cinema-os.lighting-color.v0.6",
        "analysis_method": "sampled_grayscale_luminance_and_display_referred_rgb_hsv_statistics",
        "input": {
            "file_name": path.name,
            "resolution": {"width": width, "height": height},
            "fps": round(fps, 4),
            "frame_count_reported": frame_count,
        },
        "sampling": {
            "requested_frames_per_second": sample_rate,
            "actual_frames_per_second": round(actual_rate, 4),
            "sampled_frames": len(samples),
            "analysis_resolution": {
                "width": int(_resize_for_analysis.__name__ == "_resize_for_analysis") and min(width, max_analysis_width),
                "height": None,
            },
        },
        "samples": samples,
        "shot_profiles": profiles,
        "adjacent_shot_cues": transitions,
        "limitations": [
            "Grayscale luminance statistics are display-referred and do not measure scene-referred exposure.",
            "RGB channel means and HSV saturation are influenced by scene content, encoding, white balance, and grading.",
            "No light-source direction, color temperature, camera exposure metadata, or creative intent is inferred.",
            "Shot profiles depend on the base shot intervals and the lighting sampling rate.",
        ],
    }

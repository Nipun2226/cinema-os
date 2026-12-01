"""Classical-computer-vision utilities for the CINEMA OS v0.2 prototype.

All outputs are measurable heuristics, not semantic understanding or creative judgments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math


class VisionDependencyError(RuntimeError):
    """Raised when optional vision dependencies are unavailable."""


class VideoAnalysisError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


def _vision_libs():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise VisionDependencyError('Video analysis requires optional dependencies. Install with: python -m pip install -e ".[vision]"') from exc
    return cv2, np


def _resize_for_analysis(frame, max_width: int = 640):
    cv2, _ = _vision_libs()
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)


def _hsv_histogram(frame):
    cv2, _ = _vision_libs()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.astype("float32")


def shot_difference(previous_hist, current_hist) -> float:
    """Return a Bhattacharyya histogram distance in the [0, 1] range."""
    cv2, _ = _vision_libs()
    return float(cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA))


def lighting_metrics(frame) -> dict[str, float | str]:
    """Measure frame luminance distribution and highlight/shadow clipping."""
    cv2, np = _vision_libs()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pixels = gray.astype(np.float32)
    p5, p50, p95 = np.percentile(pixels, [5, 50, 95])
    mean, std = float(np.mean(pixels)), float(np.std(pixels))
    brightness = mean / 255.0
    hint = "dark_average_luminance" if brightness < 0.25 else "bright_average_luminance" if brightness > 0.80 else "midrange_average_luminance"
    return {
        "mean_luminance_0_255": round(mean, 3),
        "median_luminance_0_255": round(float(p50), 3),
        "std_luminance_0_255": round(std, 3),
        "p05_luminance_0_255": round(float(p5), 3),
        "p95_luminance_0_255": round(float(p95), 3),
        "p95_minus_p05_range": round(float(p95 - p5), 3),
        "shadow_clipping_fraction": round(float(np.mean(pixels <= 5)), 5),
        "highlight_clipping_fraction": round(float(np.mean(pixels >= 250)), 5),
        "exposure_hint": hint,
    }


def color_metrics(frame) -> dict[str, Any]:
    """Measure display-referred RGB channel means and HSV saturation.

    These statistics describe encoded image pixels. They do not infer
    illuminant color temperature, white balance, or grading intent.
    """
    cv2, np = _vision_libs()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    means = np.mean(rgb, axis=(0, 1))
    red, green, blue = (float(value) for value in means)
    rg_difference = np.abs(rgb[:, :, 0] - rgb[:, :, 1])
    yb_difference = np.abs(0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2])
    colorfulness = (
        math.sqrt(float(np.var(rg_difference)) + float(np.var(yb_difference)))
        + 0.3 * math.sqrt(float(np.mean(rg_difference)) ** 2 + float(np.mean(yb_difference)) ** 2)
    )
    return {
        "mean_rgb_channel_values_0_255": {
            "red": round(red, 3),
            "green": round(green, 3),
            "blue": round(blue, 3),
        },
        "mean_saturation_0_255": round(float(np.mean(saturation)), 3),
        "median_saturation_0_255": round(float(np.median(saturation)), 3),
        "high_saturation_pixel_fraction": round(float(np.mean(saturation >= 200)), 5),
        "colorfulness_heuristic": round(float(colorfulness), 3),
        "interpretation_limit": (
            "RGB means and saturation are display-referred image statistics. "
            "They are influenced by scene content, exposure, white balance, "
            "camera encoding, and grading; they do not identify the light source "
            "or infer color temperature."
        ),
    }


def composition_metrics(frame) -> dict[str, Any]:
    """Return a 3x3 edge-activity map, not a subject/saliency detector."""
    cv2, np = _vision_libs()
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 80, 160)
    height, width = edges.shape
    rows, flat = [], []
    row_names, col_names = ("top", "middle", "bottom"), ("left", "center", "right")
    for row in range(3):
        values = []
        y0, y1 = round(row * height / 3), round((row + 1) * height / 3)
        for col in range(3):
            x0, x1 = round(col * width / 3), round((col + 1) * width / 3)
            cell = edges[y0:y1, x0:x1]
            value = round(float(np.mean(cell > 0)) if cell.size else 0.0, 5)
            values.append(value)
            flat.append(value)
        rows.append(values)
    index = int(np.argmax(flat)) if flat else 0
    zone = f"{row_names[index // 3]}_{col_names[index % 3]}" if flat and max(flat) > 0 else "none"
    return {
        "visual_activity_grid_edge_density": rows,
        "most_edge_active_zone": zone,
        "edge_density_total": round(float(np.mean(edges > 0)), 5),
        "interpretation_limit": "Edge density is a low-level visual-activity proxy. It does not locate the subject, infer intent, or determine whether a composition is good.",
    }


def motion_between_frames(previous_frame, current_frame, elapsed_seconds: float) -> dict[str, Any]:
    """Estimate median feature displacement; this is an image-motion proxy."""
    cv2, np = _vision_libs()
    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("elapsed_seconds must be finite and greater than zero")
    prev_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=300, qualityLevel=0.01, minDistance=8, blockSize=7)
    if points is None or len(points) < 8:
        return {"status": "insufficient_features", "tracked_features": 0 if points is None else int(len(points))}
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, points, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if next_points is None or status is None:
        return {"status": "tracking_failed", "tracked_features": 0}
    valid = status.reshape(-1) == 1
    old, new = points.reshape(-1, 2)[valid], next_points.reshape(-1, 2)[valid]
    if len(old) < 8:
        return {"status": "insufficient_tracks", "tracked_features": int(len(old))}
    displacement = new - old
    dx, dy = float(np.median(displacement[:, 0])), float(np.median(displacement[:, 1]))
    magnitudes = np.linalg.norm(displacement, axis=1)
    magnitude = float(np.median(magnitudes))
    height, width = prev_gray.shape
    speed = magnitude / max(1.0, math.hypot(width, height)) / elapsed_seconds
    if abs(dx) > 1.25 * max(abs(dy), 0.05):
        direction, pattern = ("rightward_image_flow" if dx > 0 else "leftward_image_flow"), "horizontal_dominant"
    elif abs(dy) > 1.25 * max(abs(dx), 0.05):
        direction, pattern = ("downward_image_flow" if dy > 0 else "upward_image_flow"), "vertical_dominant"
    elif magnitude < 0.25:
        direction, pattern = "near_static", "low_global_displacement"
    else:
        direction, pattern = "mixed_image_flow", "mixed_or_complex"
    level = "very_low" if speed < 0.002 else "low" if speed < 0.01 else "moderate" if speed < 0.03 else "high"
    return {
        "status": "ok", "tracked_features": int(len(old)),
        "median_dx_pixels": round(dx, 3), "median_dy_pixels": round(dy, 3),
        "median_displacement_pixels": round(magnitude, 3),
        "normalized_motion_per_second": round(float(speed), 6),
        "dominant_image_flow": direction, "motion_pattern": pattern,
        "motion_level_heuristic": level,
        "interpretation_limit": "Optical flow measures apparent image motion. It cannot reliably separate camera motion from subject/object motion or rolling-shutter effects.",
    }


def _aggregate_numeric(records: list[dict[str, Any]], key: str) -> float | None:
    _, np = _vision_libs()
    values = [float(item[key]) for item in records if item.get("status") == "ok" and key in item]
    return round(float(np.median(values)), 6) if values else None


def analyze_video(file_path: str | Path, *, sample_rate: float = 2.0,
                  scene_threshold: float = 0.55, min_shot_seconds: float = 1.0,
                  max_analysis_width: int = 640) -> dict[str, Any]:
    """Analyze a video with classical CV heuristics and return JSON-serializable data."""
    cv2, np = _vision_libs()
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Video does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a video file, received a directory: {path}")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and greater than zero")
    if not math.isfinite(scene_threshold) or not 0 < scene_threshold <= 1:
        raise ValueError("scene_threshold must be finite and between 0 and 1")
    if not math.isfinite(min_shot_seconds) or min_shot_seconds < 0:
        raise ValueError("min_shot_seconds must be finite and non-negative")
    if max_analysis_width < 96:
        raise ValueError("max_analysis_width must be at least 96 pixels")

    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise VideoAnalysisError(f"OpenCV could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise VideoAnalysisError("Video metadata is incomplete (FPS or dimensions unavailable).")
    duration = frame_count / fps if frame_count > 0 else None
    stride = max(1, int(round(fps / sample_rate)))
    actual_rate = fps / stride
    sampled, previous_frame, previous_hist, previous_time = 0, None, None, None
    motion_records, lighting_records, composition_records, transitions = [], [], [], []
    last_boundary, frame_index, sample_shape = 0.0, 0, None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                analyzed = _resize_for_analysis(frame, max_analysis_width)
                timestamp = frame_index / fps
                hist = _hsv_histogram(analyzed)
                lighting_records.append(lighting_metrics(analyzed))
                composition_records.append(composition_metrics(analyzed))
                if sample_shape is None:
                    sample_shape = (int(analyzed.shape[1]), int(analyzed.shape[0]))
                if previous_frame is not None:
                    score = shot_difference(previous_hist, hist)
                    if score >= scene_threshold and timestamp - last_boundary >= min_shot_seconds:
                        transitions.append({"timestamp_seconds": round(timestamp, 4), "histogram_distance": round(score, 5), "frame_index": frame_index})
                        last_boundary = timestamp
                    motion_records.append(motion_between_frames(previous_frame, analyzed, timestamp - previous_time))
                previous_frame, previous_hist, previous_time = analyzed, hist, timestamp
                sampled += 1
            frame_index += 1
    finally:
        capture.release()
    if sampled == 0:
        raise VideoAnalysisError("No decodable video frames were found.")
    if duration is None or duration <= 0:
        duration = max(0.0, (frame_index - 1) / fps)

    boundaries = [0.0] + [float(item["timestamp_seconds"]) for item in transitions]
    shots = []
    for index, start in enumerate(boundaries):
        end = boundaries[index + 1] if index + 1 < len(boundaries) else float(duration)
        if end >= start:
            shots.append({"shot_number": index + 1, "start_seconds": round(start, 4),
                          "end_seconds": round(end, 4), "duration_seconds": round(max(0.0, end - start), 4)})
    lighting = {}
    for key in ("mean_luminance_0_255", "median_luminance_0_255", "std_luminance_0_255",
                "p95_minus_p05_range", "shadow_clipping_fraction", "highlight_clipping_fraction"):
        lighting[key] = round(float(np.median([r[key] for r in lighting_records])), 5)
    median_brightness = float(np.median([r["mean_luminance_0_255"] / 255.0 for r in lighting_records]))
    lighting["average_exposure_hint"] = "dark_average_luminance" if median_brightness < 0.25 else "bright_average_luminance" if median_brightness > 0.80 else "midrange_average_luminance"
    grid = np.median(np.asarray([r["visual_activity_grid_edge_density"] for r in composition_records]), axis=0).tolist()
    grid = [[round(float(value), 5) for value in row] for row in grid]
    active_index = int(np.argmax(np.asarray(grid)))
    row_names, col_names = ("top", "middle", "bottom"), ("left", "center", "right")
    zone = f"{row_names[active_index // 3]}_{col_names[active_index % 3]}" if any(v > 0 for row in grid for v in row) else "none"
    edge_density = round(float(np.median([r["edge_density_total"] for r in composition_records])), 5)
    return {
        "schema_version": "cinema-os.analysis.v0.2", "analysis_method": "classical_computer_vision_heuristics",
        "input": {"file_name": path.name, "file_size_bytes": path.stat().st_size,
                  "duration_seconds": round(float(duration), 4), "fps": round(fps, 4),
                  "frame_count_reported": frame_count, "resolution": {"width": width, "height": height}},
        "sampling": {"requested_samples_per_second": sample_rate, "actual_samples_per_second": round(actual_rate, 4),
                     "sampled_frames": sampled, "analysis_resolution": {"width": sample_shape[0], "height": sample_shape[1]}},
        "shot_detection": {"method": "HSV_histogram_Bhattacharyya_distance", "threshold": scene_threshold,
                           "minimum_shot_seconds": min_shot_seconds, "detected_transition_count": len(transitions),
                           "transitions": transitions, "shots": shots,
                           "limitation": "Sampled histogram changes detect likely visual cuts, not semantic scenes. Fast motion, flashes, fades, lighting changes, or sparse sampling can cause missed or false boundaries."},
        "camera_motion_proxy": {"method": "sparse_Lucas_Kanade_optical_flow_median_displacement",
                                "valid_pairs": sum(1 for r in motion_records if r.get("status") == "ok"),
                                "total_pairs": len(motion_records),
                                "median_normalized_motion_per_second": _aggregate_numeric(motion_records, "normalized_motion_per_second"),
                                "median_dx_pixels": _aggregate_numeric(motion_records, "median_dx_pixels"),
                                "median_dy_pixels": _aggregate_numeric(motion_records, "median_dy_pixels"),
                                "pairwise_measurements": motion_records,
                                "limitation": "Apparent image motion is not equivalent to camera motion. Moving subjects, parallax, stabilization, zoom, and rolling shutter can affect the estimate."},
        "composition_heuristics": {"metric": "Canny edge density across a 3x3 image grid",
                                   "visual_activity_grid_edge_density": grid, "most_edge_active_zone": zone,
                                   "median_total_edge_density": edge_density,
                                   "limitation": "Edge activity does not identify subjects, gaze, visual saliency, balance, or artistic quality. It is not a rule-of-thirds score."},
        "lighting_analysis": {"metric": "grayscale luminance distribution on sampled frames", **lighting,
                              "limitation": "Luminance statistics do not measure scene-referred exposure, camera sensor dynamic range, color temperature, lighting direction, or intent."},
        "caveats": ["This report uses classical-computer-vision measurements, not a trained cinematic AI model.",
                    "Review source footage before making creative or production decisions from these metrics.",
                    "Shot boundaries and motion estimates depend on sampling rate and threshold settings."],
    }


def extract_frames(file_path: str | Path, output_dir: str | Path, *, interval_seconds: float = 2.0,
                   image_extension: str = ".jpg", max_width: int | None = None) -> dict[str, Any]:
    """Extract one frame at regular intervals into a user-selected directory."""
    cv2, _ = _vision_libs()
    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be finite and greater than zero")
    if image_extension.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("image_extension must be .jpg, .jpeg, or .png")
    if max_width is not None and max_width < 96:
        raise ValueError("max_width must be at least 96 pixels")
    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise VideoAnalysisError(f"OpenCV could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise VideoAnalysisError("Video FPS is unavailable; cannot extract frames by time.")
    stride, extracted, frame_index = max(1, int(round(fps * interval_seconds))), [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                if max_width is not None:
                    frame = _resize_for_analysis(frame, max_width)
                timestamp = frame_index / fps
                name = f"frame_{len(extracted) + 1:05d}_t{int(round(timestamp * 1000)):010d}{image_extension.lower()}"
                output_path = destination / name
                if not cv2.imwrite(str(output_path), frame):
                    raise VideoAnalysisError(f"Could not write extracted frame: {output_path}")
                extracted.append({"path": str(output_path.resolve()), "timestamp_seconds": round(timestamp, 4), "frame_index": frame_index})
            frame_index += 1
    finally:
        capture.release()
    return {"source": str(path.resolve()), "output_directory": str(destination.resolve()),
            "interval_seconds_requested": interval_seconds, "frames_extracted": len(extracted), "frames": extracted}

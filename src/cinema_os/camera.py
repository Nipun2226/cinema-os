"""Global image-motion analysis for CINEMA OS v0.4.

This module estimates a robust affine transform between sampled frames. The
labels are camera-movement *candidates* and are only plausible when much of
the tracked image content belongs to a relatively static scene/background.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math


class CameraAnalysisError(RuntimeError):
    """Raised when a video cannot be opened or decoded for camera analysis."""


def estimate_global_motion(previous_frame: Any, current_frame: Any, elapsed_seconds: float) -> dict[str, Any]:
    """Estimate dominant global image transform using sparse flow + RANSAC."""
    import cv2
    import numpy as np

    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("elapsed_seconds must be finite and greater than zero")
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY) if len(previous_frame.shape) == 3 else previous_frame
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY) if len(current_frame.shape) == 3 else current_frame
    points = cv2.goodFeaturesToTrack(
        previous_gray, maxCorners=700, qualityLevel=0.01,
        minDistance=7, blockSize=7,
    )
    if points is None or len(points) < 12:
        return {
            "status": "insufficient_features",
            "tracked_features": 0 if points is None else int(len(points)),
            "movement_candidate": "uncertain",
            "confidence_hint": 0.0,
        }

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, points, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if next_points is None or status is None:
        return {"status": "tracking_failed", "tracked_features": 0,
                "movement_candidate": "uncertain", "confidence_hint": 0.0}

    valid = status.reshape(-1) == 1
    old_points = points.reshape(-1, 2)[valid]
    new_points = next_points.reshape(-1, 2)[valid]
    if len(old_points) < 12:
        return {"status": "insufficient_tracks", "tracked_features": int(len(old_points)),
                "movement_candidate": "uncertain", "confidence_hint": 0.0}

    matrix, inliers = cv2.estimateAffinePartial2D(
        old_points, new_points, method=cv2.RANSAC,
        ransacReprojThreshold=3.0, maxIters=2000,
        confidence=0.99, refineIters=10,
    )
    if matrix is None or inliers is None:
        return {"status": "affine_estimation_failed", "tracked_features": int(len(old_points)),
                "movement_candidate": "uncertain", "confidence_hint": 0.0}

    a, b, tx = (float(v) for v in matrix[0])
    c, d, ty = (float(v) for v in matrix[1])
    scale = math.sqrt(a * a + c * c)
    rotation_degrees = math.degrees(math.atan2(c, a))
    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_ratio = float(inlier_mask.mean()) if len(inlier_mask) else 0.0
    inlier_displacements = new_points[inlier_mask] - old_points[inlier_mask]
    median_residual_motion = (
        float(np.median(np.linalg.norm(inlier_displacements - np.array([tx, ty]), axis=1)))
        if len(inlier_displacements) else None
    )
    height, width = previous_gray.shape[:2]
    diagonal = max(1.0, math.hypot(width, height))
    normalized_translation_per_second = math.hypot(tx, ty) / diagonal / elapsed_seconds

    if inlier_ratio < 0.25 or len(old_points) < 20:
        candidate = "uncertain_low_global_consensus"
    elif scale >= 1.015:
        candidate = "zoom_in_candidate"
    elif scale <= 0.985:
        candidate = "zoom_out_candidate"
    elif abs(rotation_degrees) >= 0.75:
        candidate = "roll_clockwise_candidate" if rotation_degrees > 0 else "roll_counterclockwise_candidate"
    elif abs(tx) >= 1.0 and abs(tx) >= 1.25 * max(abs(ty), 0.1):
        candidate = "pan_right_candidate" if tx < 0 else "pan_left_candidate"
    elif abs(ty) >= 1.0 and abs(ty) >= 1.25 * max(abs(tx), 0.1):
        candidate = "tilt_up_candidate" if ty > 0 else "tilt_down_candidate"
    elif normalized_translation_per_second < 0.0015 and abs(scale - 1.0) < 0.01:
        candidate = "locked_off_or_low_motion_candidate"
    else:
        candidate = "complex_or_uncertain_motion"

    return {
        "status": "ok",
        "tracked_features": int(len(old_points)),
        "ransac_inliers": int(inlier_mask.sum()),
        "ransac_inlier_ratio": round(inlier_ratio, 5),
        "translation_x_pixels": round(tx, 3),
        "translation_y_pixels": round(ty, 3),
        "scale_change_ratio": round(scale, 6),
        "rotation_degrees": round(rotation_degrees, 4),
        "normalized_translation_per_second": round(normalized_translation_per_second, 6),
        "median_inlier_displacement_residual_pixels": (
            None if median_residual_motion is None else round(median_residual_motion, 3)
        ),
        "movement_candidate": candidate,
        "confidence_hint": round(max(0.0, min(1.0, inlier_ratio)), 4),
        "interpretation_limit": (
            "This is a global image-transform candidate, not proof of a physical camera move. "
            "Moving foregrounds, parallax, rolling shutter, stabilization, zoom lenses, "
            "low texture, and cuts can invalidate the camera interpretation. A static "
            "background-dominant scene is the most favorable case."
        ),
    }


def analyze_camera_movement(
    file_path: str | Path,
    *,
    sample_rate: float = 2.0,
    max_analysis_width: int = 640,
) -> dict[str, Any]:
    """Estimate global affine image movement between sampled frames in a video."""
    import cv2
    import numpy as np

    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and greater than zero")
    if max_analysis_width < 96:
        raise ValueError("max_analysis_width must be at least 96 pixels")

    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise CameraAnalysisError(f"OpenCV could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise CameraAnalysisError("Video metadata is incomplete (FPS or dimensions unavailable).")

    stride = max(1, int(round(fps / sample_rate)))
    previous = None
    previous_time = None
    measurements = []
    sampled = 0
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                h, w = frame.shape[:2]
                if w > max_analysis_width:
                    scale = max_analysis_width / float(w)
                    frame = cv2.resize(
                        frame, (max_analysis_width, max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                timestamp = frame_index / fps
                if previous is not None:
                    measured = estimate_global_motion(previous, frame, timestamp - previous_time)
                    measured["from_timestamp_seconds"] = round(float(previous_time), 4)
                    measured["to_timestamp_seconds"] = round(float(timestamp), 4)
                    measurements.append(measured)
                previous, previous_time = frame, timestamp
                sampled += 1
            frame_index += 1
    finally:
        capture.release()

    if sampled == 0:
        raise CameraAnalysisError("No decodable video frames were found.")

    valid = [item for item in measurements if item.get("status") == "ok"]
    candidates = [item["movement_candidate"] for item in valid
                  if item["movement_candidate"] != "uncertain_low_global_consensus"]
    dominant = None
    if candidates:
        counts = {name: candidates.count(name) for name in set(candidates)}
        dominant = max(counts, key=counts.get)

    return {
        "schema_version": "cinema-os.camera-intelligence.v0.4",
        "method": "sparse_lucas_kanade_flow_plus_ransac_partial_affine",
        "input": {
            "file_name": path.name,
            "resolution": {"width": width, "height": height},
            "fps": round(fps, 4),
            "frame_count_reported": frame_count,
        },
        "sampling": {
            "requested_frames_per_second": sample_rate,
            "actual_frames_per_second": round(fps / stride, 4),
            "sampled_frames": sampled,
        },
        "summary": {
            "measured_frame_pairs": len(measurements),
            "valid_global_transforms": len(valid),
            "dominant_candidate": dominant,
        },
        "pairwise_measurements": measurements,
        "limitations": [
            "Movement labels are candidates inferred from global image motion, not physical camera telemetry.",
            "A static, background-dominant scene is assumed; subject motion and parallax can dominate.",
            "The affine model does not fully describe perspective changes, complex handheld motion, or rolling shutter.",
            "A cut between sample frames can produce an invalid transform; use the shot detector to interpret timestamps.",
        ],
    }

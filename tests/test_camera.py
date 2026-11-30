from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cinema_os.camera import analyze_camera_movement, estimate_global_motion


def _texture(seed=7, height=180, width=260):
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def _write_test_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG VideoWriter is unavailable")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_global_motion_estimates_translation_direction():
    original = _texture()
    matrix = np.float32([[1, 0, 8], [0, 1, 1]])
    shifted = cv2.warpAffine(original, matrix, (260, 180))
    result = estimate_global_motion(original, shifted, 0.5)
    assert result["status"] == "ok"
    assert result["ransac_inlier_ratio"] > 0.25
    assert result["translation_x_pixels"] > 4
    assert result["movement_candidate"] == "pan_left_candidate"
    assert "not proof of a physical camera move" in result["interpretation_limit"]


def test_global_motion_rejects_invalid_elapsed_time():
    frame = _texture()
    with pytest.raises(ValueError):
        estimate_global_motion(frame, frame, 0)


def test_camera_video_analysis_returns_json_report(tmp_path):
    video = tmp_path / "slow_pan.avi"
    first = _texture(seed=11, height=120, width=180)
    second = cv2.warpAffine(first, np.float32([[1, 0, 5], [0, 1, 0]]), (180, 120))
    third = cv2.warpAffine(first, np.float32([[1, 0, 10], [0, 1, 0]]), (180, 120))
    _write_test_video(video, [first] * 10 + [second] * 10 + [third] * 10)
    report = analyze_camera_movement(video, sample_rate=2.0, max_analysis_width=180)
    assert report["schema_version"] == "cinema-os.camera-intelligence.v0.4"
    assert report["sampling"]["sampled_frames"] == 6
    assert len(report["pairwise_measurements"]) == 5
    json.dumps(report)

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cinema_os.vision import (
    VideoAnalysisError,
    analyze_video,
    composition_metrics,
    extract_frames,
    lighting_metrics,
    motion_between_frames,
)


def _write_test_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG VideoWriter is unavailable in this environment")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_lighting_metrics_detect_uniform_dark_frame():
    frame = np.full((90, 160, 3), 20, dtype=np.uint8)
    metrics = lighting_metrics(frame)
    assert metrics["mean_luminance_0_255"] == 20.0
    assert metrics["exposure_hint"] == "dark_average_luminance"
    assert metrics["shadow_clipping_fraction"] == 0.0


def test_composition_metrics_returns_nine_zones():
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (8, 8), (48, 80), (255, 255, 255), 2)
    metrics = composition_metrics(frame)
    grid = metrics["visual_activity_grid_edge_density"]
    assert len(grid) == 3
    assert all(len(row) == 3 for row in grid)
    assert metrics["edge_density_total"] > 0
    assert "does not locate the subject" in metrics["interpretation_limit"]
    blank_metrics = composition_metrics(np.zeros((90, 160, 3), dtype=np.uint8))
    assert blank_metrics["most_edge_active_zone"] == "none"


def test_motion_proxy_handles_translated_texture():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, (120, 180, 3), dtype=np.uint8)
    matrix = np.float32([[1, 0, 4], [0, 1, 0]])
    moved = cv2.warpAffine(frame, matrix, (180, 120))
    result = motion_between_frames(frame, moved, 0.5)
    assert result["status"] == "ok"
    assert result["tracked_features"] >= 8
    assert result["median_dx_pixels"] > 0
    assert "cannot reliably separate" in result["interpretation_limit"]


def test_analyze_video_detects_a_large_visual_cut_and_returns_json(tmp_path):
    video = tmp_path / "two_shots.avi"
    rng = np.random.default_rng(3)
    first = rng.integers(0, 100, (96, 160, 3), dtype=np.uint8)
    second = rng.integers(150, 255, (96, 160, 3), dtype=np.uint8)
    frames = [first.copy() for _ in range(10)] + [second.copy() for _ in range(10)]
    _write_test_video(video, frames)
    report = analyze_video(
        video, sample_rate=2.0, scene_threshold=0.45,
        min_shot_seconds=0.2, max_analysis_width=160,
    )
    assert report["schema_version"] == "cinema-os.analysis.v0.2"
    assert report["input"]["duration_seconds"] == pytest.approx(2.0, abs=0.15)
    assert report["sampling"]["sampled_frames"] == 4
    assert report["shot_detection"]["detected_transition_count"] >= 1
    assert len(report["shot_detection"]["shots"]) >= 2
    assert len(report["composition_heuristics"]["visual_activity_grid_edge_density"]) == 3
    json.dumps(report)


def test_extract_frames_writes_expected_sample_count(tmp_path):
    video = tmp_path / "extract.avi"
    frames = []
    for index in range(20):
        sample = np.zeros((96, 160, 3), dtype=np.uint8)
        cv2.putText(sample, str(index), (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 255, 255), 2)
        frames.append(sample)
    _write_test_video(video, frames)
    output = tmp_path / "frames"
    result = extract_frames(video, output, interval_seconds=0.5)
    assert result["frames_extracted"] == 4
    assert len(list(output.glob("*.jpg"))) == 4


def test_analyze_video_rejects_non_video_file(tmp_path):
    invalid = tmp_path / "empty.mp4"
    invalid.write_bytes(b"not a video")
    with pytest.raises(VideoAnalysisError):
        analyze_video(invalid)

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cinema_os.lighting import analyze_lighting_color
from cinema_os.vision import color_metrics


def _write_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG VideoWriter is unavailable")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_color_metrics_reports_channel_means_and_saturation():
    frame = np.zeros((96, 160, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 200)  # BGR input
    result = color_metrics(frame)
    assert result["mean_rgb_channel_values_0_255"] == {
        "red": 200.0, "green": 20.0, "blue": 10.0
    }
    assert result["mean_saturation_0_255"] > 200
    assert result["colorfulness_heuristic"] > 0
    assert "do not identify the light source" in result["interpretation_limit"]


def test_lighting_color_profiles_shots_and_reports_adjacent_deltas(tmp_path):
    video = tmp_path / "color_change.avi"
    first = np.zeros((96, 160, 3), dtype=np.uint8)
    first[:, :] = (20, 20, 20)
    second = np.zeros((96, 160, 3), dtype=np.uint8)
    second[:, :] = (10, 30, 210)
    _write_video(video, [first.copy() for _ in range(10)] + [second.copy() for _ in range(10)])
    report = analyze_lighting_color(
        video,
        [
            {"shot_number": 1, "start_seconds": 0.0, "end_seconds": 1.0},
            {"shot_number": 2, "start_seconds": 1.0, "end_seconds": 2.0},
        ],
        sample_rate=2.0,
        max_analysis_width=160,
    )
    assert report["schema_version"] == "cinema-os.lighting-color.v0.6"
    assert report["sampling"]["sampled_frames"] == 4
    assert report["sampling"]["analysis_resolution"] == {"width": 160, "height": 96}
    assert report["shot_profiles"][0]["sampled_frames"] == 2
    assert report["shot_profiles"][1]["sampled_frames"] == 2
    cue = report["adjacent_shot_cues"][0]
    assert cue["mean_luminance_delta_0_255"] > 0
    assert cue["rgb_channel_mean_deltas_0_255"]["red"] > 100
    json.dumps(report)


def test_lighting_color_rejects_invalid_intervals(tmp_path):
    video = tmp_path / "one.avi"
    frame = np.full((96, 160, 3), 80, dtype=np.uint8)
    _write_video(video, [frame.copy() for _ in range(10)])
    with pytest.raises(ValueError):
        analyze_lighting_color(
            video, [{"shot_number": 1, "start_seconds": -1, "end_seconds": 1}]
        )

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cinema_os.detection import analyze_video_objects, serialize_detections, track_detections


def test_serialize_detections_normalizes_boxes_and_regions():
    rows = serialize_detections(
        boxes=[[10, 20, 90, 80], [-10, 10, 30, 30]],
        scores=[0.95, 0.60],
        labels=[1, 3],
        id2label={1: "person", 3: "car"},
        width=100,
        height=100,
        threshold=0.5,
    )
    assert len(rows) == 2
    assert rows[0]["class_name"] == "person"
    assert rows[0]["person_candidate"] is True
    assert rows[0]["center_normalized"] == [0.5, 0.5]
    assert rows[0]["frame_region"] == "middle_center"
    assert rows[1]["box_xyxy_pixels"][0] == 0.0


def test_serialize_detections_filters_low_confidence_and_invalid_boxes():
    rows = serialize_detections(
        boxes=[[0, 0, 20, 20], [10, 10, 5, 5]],
        scores=[0.2, 0.99], labels=[1, 1], id2label={1: "person"},
        width=100, height=100, threshold=0.5,
    )
    assert rows == []


def _write_test_video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG VideoWriter is unavailable")
    for frame in frames:
        writer.write(frame)
    writer.release()


class FakeDetector:
    model_id = "fake-detector"
    device = "cpu"

    def __call__(self, frame):
        height, width = frame.shape[:2]
        return serialize_detections(
            boxes=[[width * 0.25, height * 0.10, width * 0.75, height * 0.95]],
            scores=[0.9], labels=[1], id2label={1: "person"},
            width=width, height=height,
        )


def test_analyze_video_objects_uses_injected_detector_and_shot_summaries(tmp_path):
    video = tmp_path / "people.avi"
    frame = np.zeros((96, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (40, 8), (120, 90), (255, 255, 255), -1)
    _write_test_video(video, [frame.copy() for _ in range(20)])
    result = analyze_video_objects(
        video,
        detector=FakeDetector(),
        sample_rate=1.0,
        shots=[{"shot_number": 1, "start_seconds": 0.0, "end_seconds": 2.0}],
    )
    assert result["model"] == "fake-detector"
    assert result["summary"]["frames_with_person_candidate"] == 2
    assert result["frames"][0]["largest_person_box_candidate"]["class_name"] == "person"
    assert result["shot_summaries"][0]["person_detected_in_samples"] is True
    assert result["summary"]["track_count"] == 1
    assert len(result["tracks"]) == 1



def test_track_detections_associates_boxes_and_adds_person_scale_hint():
    def det(box):
        x1, y1, x2, y2 = box
        return {
            "class_name": "person",
            "class_id": 1,
            "person_candidate": True,
            "confidence": 0.9,
            "box_xyxy_normalized": box,
            "center_normalized": [(x1 + x2) / 2, (y1 + y2) / 2],
            "area_fraction": (x2 - x1) * (y2 - y1),
        }

    frames = [
        {"timestamp_seconds": 0.0, "detections": [det([0.2, 0.1, 0.5, 0.9])]},
        {"timestamp_seconds": 1.0, "detections": [det([0.22, 0.1, 0.52, 0.9])]},
        {"timestamp_seconds": 2.0, "detections": [det([0.24, 0.1, 0.54, 0.9])]},
    ]
    tracked_frames, tracks = track_detections(frames)
    ids = [frame["detections"][0]["track_id"] for frame in tracked_frames]
    assert ids == [ids[0], ids[0], ids[0]]
    assert len(tracks) == 1
    assert tracks[0]["observation_count"] == 3
    assert tracks[0]["duration_seconds"] == 2.0
    assert tracked_frames[0]["detections"][0]["person_size_in_frame_hint"] == "person_fills_or_is_cropped_by_frame"

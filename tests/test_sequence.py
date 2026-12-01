from __future__ import annotations

import json

import pytest

from cinema_os.sequence import build_sequence_report


def _base():
    return {
        "input": {"file_name": "test.mp4", "duration_seconds": 4.0},
        "shot_detection": {
            "shots": [
                {"shot_number": 1, "start_seconds": 0.0, "end_seconds": 2.0, "duration_seconds": 2.0},
                {"shot_number": 2, "start_seconds": 2.0, "end_seconds": 4.0, "duration_seconds": 2.0},
            ]
        },
    }


def test_sequence_report_combines_camera_and_detection_per_shot():
    camera = {
        "pairwise_measurements": [
            {
                "status": "ok", "from_timestamp_seconds": 0.0, "to_timestamp_seconds": 1.0,
                "movement_candidate": "pan_left_candidate",
                "normalized_translation_per_second": 0.01,
                "ransac_inlier_ratio": 0.8, "scale_change_ratio": 1.0,
                "rotation_degrees": 0.0,
            },
            {
                "status": "ok", "from_timestamp_seconds": 1.0, "to_timestamp_seconds": 2.0,
                "movement_candidate": "pan_left_candidate",
                "normalized_translation_per_second": 0.02,
                "ransac_inlier_ratio": 0.9, "scale_change_ratio": 1.0,
                "rotation_degrees": 0.1,
            },
            {
                "status": "ok", "from_timestamp_seconds": 1.5, "to_timestamp_seconds": 2.5,
                "movement_candidate": "zoom_in_candidate",
                "normalized_translation_per_second": 0.03,
                "ransac_inlier_ratio": 0.7, "scale_change_ratio": 1.02,
                "rotation_degrees": 0.0,
            },
            {
                "status": "ok", "from_timestamp_seconds": 2.0, "to_timestamp_seconds": 3.0,
                "movement_candidate": "locked_off_or_low_motion_candidate",
                "normalized_translation_per_second": 0.0,
                "ransac_inlier_ratio": 0.95, "scale_change_ratio": 1.0,
                "rotation_degrees": 0.0,
            },
        ]
    }
    detections = {
        "frames": [
            {
                "timestamp_seconds": 0.5,
                "detections": [
                    {"class_name": "person", "person_candidate": True,
                     "person_size_in_frame_hint": "large_person_in_frame", "track_id": 3},
                    {"class_name": "dog", "person_candidate": False, "track_id": 4},
                ],
            },
            {
                "timestamp_seconds": 2.5,
                "detections": [
                    {"class_name": "person", "person_candidate": True,
                     "person_size_in_frame_hint": "medium_person_in_frame", "track_id": 3},
                ],
            },
        ]
    }

    report = build_sequence_report(_base(), camera_analysis=camera, object_detection=detections)

    assert report["schema_version"] == "cinema-os.sequence-intelligence.v0.6"
    assert report["summary"]["shot_count"] == 2
    assert report["summary"]["camera_frame_pairs_assigned_to_shots"] == 3
    assert report["shots"][0]["camera_motion"]["dominant_movement_candidate"] == "pan_left_candidate"
    assert report["shots"][0]["detected_entities"]["class_detection_observations"] == {
        "dog": 1, "person": 1
    }
    assert report["shots"][1]["detected_entities"]["person_box_observations"] == 1
    transition = report["adjacent_shot_cues"][0]
    assert transition["detected_class_set_jaccard"] == 0.5
    assert transition["shared_detected_classes"] == ["person"]
    assert transition["shared_temporary_track_ids_across_cut"] == [3]
    json.dumps(report)


def test_sequence_report_works_without_optional_layers():
    report = build_sequence_report(_base())
    assert report["availability"] == {
        "shot_detection": True,
        "camera_intelligence": False,
        "object_detection": False,
        "lighting_color": False,
    }
    assert report["shots"][0]["camera_motion"] is None
    assert report["shots"][0]["detected_entities"] is None
    assert report["adjacent_shot_cues"][0]["detected_class_set_jaccard"] is None
    json.dumps(report)


def test_sequence_report_handles_no_detected_classes_without_division_by_zero():
    report = build_sequence_report(
        _base(),
        object_detection={"frames": [
            {"timestamp_seconds": 0.5, "detections": []},
            {"timestamp_seconds": 2.5, "detections": []},
        ]},
    )
    assert report["adjacent_shot_cues"][0]["detected_class_set_jaccard"] == 1.0


def test_sequence_report_rejects_invalid_shot_intervals():
    invalid = _base()
    invalid["shot_detection"]["shots"][0]["start_seconds"] = -1
    with pytest.raises(ValueError):
        build_sequence_report(invalid)


def test_sequence_report_excludes_camera_pairs_that_cross_a_shot_boundary():
    report = build_sequence_report(
        _base(),
        camera_analysis={"pairwise_measurements": [
            {
                "status": "ok", "from_timestamp_seconds": 1.5,
                "to_timestamp_seconds": 2.5, "movement_candidate": "pan_left_candidate",
                "normalized_translation_per_second": 0.1,
            }
        ]},
    )
    assert report["summary"]["camera_frame_pairs_assigned_to_shots"] == 0
    assert report["shots"][0]["camera_motion"]["measured_frame_pairs"] == 0
    assert report["shots"][1]["camera_motion"]["measured_frame_pairs"] == 0


def test_sequence_report_integrates_shot_lighting_and_adjacent_color_deltas():
    lighting = {
        "shot_profiles": [
            {
                "shot_number": 1,
                "median_measurements": {
                    "mean_luminance_0_255": 40.0,
                    "mean_saturation_0_255": 12.0,
                },
                "median_rgb_channel_means_0_255": {
                    "red": 40.0, "green": 40.0, "blue": 40.0,
                },
            },
            {
                "shot_number": 2,
                "median_measurements": {
                    "mean_luminance_0_255": 100.0,
                    "mean_saturation_0_255": 80.0,
                },
                "median_rgb_channel_means_0_255": {
                    "red": 150.0, "green": 90.0, "blue": 60.0,
                },
            },
        ]
    }
    report = build_sequence_report(_base(), lighting_analysis=lighting)
    assert report["availability"]["lighting_color"] is True
    assert report["summary"]["shots_with_lighting_color_profile"] == 2
    cue = report["adjacent_shot_cues"][0]["lighting_color_delta"]
    assert cue["mean_luminance_delta_0_255"] == 60.0
    assert cue["mean_saturation_delta_0_255"] == 68.0
    assert cue["rgb_channel_mean_deltas_0_255"] == {
        "red": 110.0, "green": 50.0, "blue": 20.0,
    }

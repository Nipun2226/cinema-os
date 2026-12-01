"""Shot-level integration and adjacent-shot continuity cues for CINEMA OS v0.5.

This module combines already-computed measurements. It does not run models or
claim semantic scene understanding; its outputs are structured evidence cues.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any
import math


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _shot_intervals(base_analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    section = base_analysis.get("shot_detection", {})
    raw_shots = section.get("shots", []) if isinstance(section, Mapping) else []
    if not isinstance(raw_shots, Sequence) or isinstance(raw_shots, (str, bytes)):
        raise ValueError("base_analysis.shot_detection.shots must be a sequence")

    shots = []
    for index, raw in enumerate(raw_shots):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Shot at index {index} must be an object")
        start = _finite_number(raw.get("start_seconds"))
        end = _finite_number(raw.get("end_seconds"))
        if start is None or end is None or start < 0 or end < start:
            raise ValueError(f"Shot at index {index} has an invalid time interval")
        shots.append({
            "shot_number": raw.get("shot_number", index + 1),
            "start_seconds": round(start, 4),
            "end_seconds": round(end, 4),
            "duration_seconds": round(max(0.0, end - start), 4),
        })
    shots.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
    return shots


def _inside_shot(timestamp: float, shot: Mapping[str, Any], is_last: bool) -> bool:
    start = float(shot["start_seconds"])
    end = float(shot["end_seconds"])
    return start <= timestamp < end or (is_last and timestamp == end)


def _median_field(records: list[Mapping[str, Any]], key: str) -> float | None:
    values = [
        number for record in records
        if (number := _finite_number(record.get(key))) is not None
    ]
    return round(float(median(values)), 6) if values else None


def _camera_for_shot(
    shot: Mapping[str, Any],
    measurements: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    start = float(shot["start_seconds"])
    end = float(shot["end_seconds"])
    internal = []
    for record in measurements:
        from_time = _finite_number(record.get("from_timestamp_seconds"))
        to_time = _finite_number(record.get("to_timestamp_seconds"))
        if from_time is None or to_time is None or to_time < from_time:
            continue
        # Only accept a pair wholly contained in this shot. A pair spanning a
        # detected cut is deliberately excluded from per-shot camera estimates.
        if from_time >= start and to_time <= end:
            internal.append(record)

    valid = [item for item in internal if item.get("status") == "ok"]
    candidates = Counter(
        str(item["movement_candidate"])
        for item in valid
        if item.get("movement_candidate")
        and item.get("movement_candidate") != "uncertain_low_global_consensus"
    )
    ordered_candidates = dict(sorted(candidates.items()))
    dominant = None
    if candidates:
        highest = max(candidates.values())
        dominant = sorted(name for name, count in candidates.items() if count == highest)[0]

    return {
        "measured_frame_pairs": len(internal),
        "valid_global_transforms": len(valid),
        "movement_candidate_counts": ordered_candidates,
        "dominant_movement_candidate": dominant,
        "median_normalized_translation_per_second": _median_field(
            valid, "normalized_translation_per_second"
        ),
        "median_ransac_inlier_ratio": _median_field(valid, "ransac_inlier_ratio"),
        "median_scale_change_ratio": _median_field(valid, "scale_change_ratio"),
        "median_rotation_degrees": _median_field(valid, "rotation_degrees"),
        "interpretation_limit": (
            "These are image-transform candidates from frame pairs fully inside this shot. "
            "They are not physical camera telemetry or proof of camera operation."
        ),
    }


def _detections_for_shot(
    shot: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    is_last: bool,
) -> tuple[dict[str, Any], set[int], set[str]]:
    selected = []
    for frame in frames:
        timestamp = _finite_number(frame.get("timestamp_seconds"))
        if timestamp is not None and _inside_shot(timestamp, shot, is_last):
            selected.append(frame)

    class_counts: Counter[str] = Counter()
    person_frames = 0
    person_observations = 0
    track_ids: set[int] = set()
    size_hints: Counter[str] = Counter()
    detection_observations = 0
    for frame in selected:
        detections = frame.get("detections", [])
        if not isinstance(detections, Sequence) or isinstance(detections, (str, bytes)):
            continue
        frame_has_person = False
        for detection in detections:
            if not isinstance(detection, Mapping):
                continue
            detection_observations += 1
            class_name = str(detection.get("class_name", "unknown"))
            class_counts[class_name] += 1
            if detection.get("person_candidate"):
                frame_has_person = True
                person_observations += 1
                hint = detection.get("person_size_in_frame_hint")
                if hint:
                    size_hints[str(hint)] += 1
            track_id = detection.get("track_id")
            if isinstance(track_id, int) and not isinstance(track_id, bool):
                track_ids.add(track_id)
        if frame_has_person:
            person_frames += 1

    data = {
        "sampled_frames": len(selected),
        "detection_observations": detection_observations,
        "class_detection_observations": dict(sorted(class_counts.items())),
        "person_detected_in_samples": person_frames > 0,
        "frames_with_person_candidate": person_frames,
        "person_box_observations": person_observations,
        "person_size_in_frame_hint_counts": dict(sorted(size_hints.items())),
        "temporary_track_ids_observed": sorted(track_ids),
        "interpretation_limit": (
            "Detector labels are model predictions. Person-box size hints are geometric "
            "measurements, not standardized cinematic shot-size classifications."
        ),
    }
    return data, track_ids, set(class_counts)


def build_sequence_report(
    base_analysis: Mapping[str, Any],
    *,
    camera_analysis: Mapping[str, Any] | None = None,
    object_detection: Mapping[str, Any] | None = None,
    lighting_analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine base shot intervals with optional camera and object observations.

    Adjacent-shot comparisons are descriptive cues (class overlap and camera
    candidate changes), not semantic continuity or editorial recommendations.
    """
    if not isinstance(base_analysis, Mapping):
        raise ValueError("base_analysis must be an object")
    shots = _shot_intervals(base_analysis)
    camera_measurements = []
    if camera_analysis is not None:
        raw = camera_analysis.get("pairwise_measurements", [])
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            camera_measurements = [item for item in raw if isinstance(item, Mapping)]

    lighting_profiles = {}
    if lighting_analysis is not None:
        raw_profiles = lighting_analysis.get("shot_profiles", [])
        if isinstance(raw_profiles, Sequence) and not isinstance(raw_profiles, (str, bytes)):
            lighting_profiles = {
                str(item.get("shot_number")): item
                for item in raw_profiles if isinstance(item, Mapping)
            }

    detection_frames = []
    if object_detection is not None:
        raw = object_detection.get("frames", [])
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            detection_frames = [item for item in raw if isinstance(item, Mapping)]

    enriched = []
    shot_track_sets: list[set[int]] = []
    shot_class_sets: list[set[str]] = []
    total_internal_camera_pairs = 0
    total_detection_samples = 0
    for index, shot in enumerate(shots):
        camera = _camera_for_shot(shot, camera_measurements) if camera_analysis is not None else None
        if camera is not None:
            total_internal_camera_pairs += camera["measured_frame_pairs"]
        if object_detection is not None:
            detections, track_ids, classes = _detections_for_shot(
                shot, detection_frames, index == len(shots) - 1
            )
            total_detection_samples += detections["sampled_frames"]
        else:
            detections, track_ids, classes = None, set(), set()
        shot_track_sets.append(track_ids)
        shot_class_sets.append(classes)
        enriched.append({
            **shot,
            "camera_motion": camera,
            "detected_entities": detections,
            "lighting_and_color": lighting_profiles.get(str(shot["shot_number"])),
        })

    transitions = []
    for index in range(len(shots) - 1):
        left_classes, right_classes = shot_class_sets[index], shot_class_sets[index + 1]
        classes_comparable = object_detection is not None
        union = left_classes | right_classes
        jaccard = (
            round(len(left_classes & right_classes) / len(union), 5)
            if classes_comparable and union else
            (1.0 if classes_comparable and not union else None)
        )
        left_camera = enriched[index]["camera_motion"]
        right_camera = enriched[index + 1]["camera_motion"]
        left_candidate = left_camera["dominant_movement_candidate"] if left_camera else None
        right_candidate = right_camera["dominant_movement_candidate"] if right_camera else None
        shared_track_ids = sorted(shot_track_sets[index] & shot_track_sets[index + 1])
        left_lighting = enriched[index]["lighting_and_color"]
        right_lighting = enriched[index + 1]["lighting_and_color"]
        lighting_cue = None
        if left_lighting is not None and right_lighting is not None:
            left_metrics = left_lighting.get("median_measurements", {})
            right_metrics = right_lighting.get("median_measurements", {})
            left_rgb = left_lighting.get("median_rgb_channel_means_0_255", {})
            right_rgb = right_lighting.get("median_rgb_channel_means_0_255", {})
            luminance_left = _finite_number(left_metrics.get("mean_luminance_0_255"))
            luminance_right = _finite_number(right_metrics.get("mean_luminance_0_255"))
            saturation_left = _finite_number(left_metrics.get("mean_saturation_0_255"))
            saturation_right = _finite_number(right_metrics.get("mean_saturation_0_255"))
            rgb_delta = {}
            for channel in ("red", "green", "blue"):
                a = _finite_number(left_rgb.get(channel))
                b = _finite_number(right_rgb.get(channel))
                rgb_delta[channel] = round(b - a, 5) if a is not None and b is not None else None
            lighting_cue = {
                "mean_luminance_delta_0_255": round(luminance_right - luminance_left, 5) if luminance_left is not None and luminance_right is not None else None,
                "mean_saturation_delta_0_255": round(saturation_right - saturation_left, 5) if saturation_left is not None and saturation_right is not None else None,
                "rgb_channel_mean_deltas_0_255": rgb_delta,
                "interpretation_limit": "These image-statistic deltas may reflect scene content, exposure, white balance, encoding, or grading; they do not isolate a lighting cause.",
            }
        transitions.append({
            "from_shot_number": shots[index]["shot_number"],
            "to_shot_number": shots[index + 1]["shot_number"],
            "boundary_time_seconds": shots[index]["end_seconds"],
            "shared_detected_classes": sorted(left_classes & right_classes),
            "classes_only_in_previous_shot": sorted(left_classes - right_classes),
            "classes_only_in_next_shot": sorted(right_classes - left_classes),
            "detected_class_set_jaccard": jaccard,
            "camera_movement_candidate_changed": (
                left_candidate != right_candidate
                if left_candidate is not None and right_candidate is not None else None
            ),
            "previous_shot_camera_candidate": left_candidate,
            "next_shot_camera_candidate": right_candidate,
            "shared_temporary_track_ids_across_cut": shared_track_ids,
            "lighting_color_delta": lighting_cue,
            "interpretation_limit": (
                "Class overlap is not proof of subject or narrative continuity. Shared temporary "
                "track IDs across a cut are a tracker diagnostic, not actor identity evidence."
            ),
        })

    return {
        "schema_version": "cinema-os.sequence-intelligence.v0.6",
        "analysis_method": "shot_interval_fusion_of_existing_measurements",
        "input": base_analysis.get("input", {}),
        "availability": {
            "shot_detection": True,
            "camera_intelligence": camera_analysis is not None,
            "object_detection": object_detection is not None,
            "lighting_color": lighting_analysis is not None,
        },
        "summary": {
            "shot_count": len(enriched),
            "adjacent_transition_count": len(transitions),
            "camera_frame_pairs_assigned_to_shots": total_internal_camera_pairs,
            "object_detection_frames_assigned_to_shots": total_detection_samples,
            "shots_with_lighting_color_profile": sum(1 for item in enriched if item["lighting_and_color"] is not None),
        },
        "shots": enriched,
        "adjacent_shot_cues": transitions,
        "limitations": [
            "Shot intervals inherit the base histogram detector's missed-cut and false-cut risks.",
            "Camera movement candidates are assigned only when both sampled frames fall inside one detected shot; pairs crossing a cut are excluded.",
            "Object classes and bounding boxes are model predictions, not verified semantic subjects.",
            "Temporary track IDs can fragment or switch and must not be treated as actor identity.",
            "Class-set overlap is a coarse visual cue, not semantic, spatial, or narrative continuity.",
            "No lens, focal length, lighting direction, color temperature, standardized shot-size, or creative-intent inference is made by this report.",
            "Lighting/color profile values are display-referred pixel statistics and cannot isolate physical lighting from scene content, exposure, white balance, encoding, or grading.",
        ],
    }

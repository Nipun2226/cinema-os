"""High-level local analysis presets for CINEMA OS Studio."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from cinema_os.vision import analyze_video


PRESETS = {
    "Quick scan": {
        "camera": False,
        "objects": False,
        "lighting": False,
        "sequence": True,
        "description": "Fast technical overview: likely cuts, image motion, composition, and luminance.",
    },
    "Director review": {
        "camera": True,
        "objects": False,
        "lighting": True,
        "sequence": True,
        "description": "Adds camera-movement candidates and shot-to-shot lighting/color measurements.",
    },
    "Full AI analysis": {
        "camera": True,
        "objects": True,
        "lighting": True,
        "sequence": True,
        "description": "Adds optional DETR object detection and temporary object tracks. Requires PyTorch.",
    },
}


def run_pipeline(
    file_path: str | Path,
    *,
    preset: str = "Director review",
    sample_rate: float = 2.0,
    detection_sample_rate: float = 0.5,
    detection_device: str = "auto",
    detection_model: str = "facebook/detr-resnet-50",
    detection_threshold: float = 0.5,
    max_analysis_width: int = 640,
    scene_threshold: float = 0.55,
    min_shot_seconds: float = 1.0,
    local_model_only: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run an end-to-end preset using only local files and local model inference."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown analysis preset: {preset}")
    settings = PRESETS[preset]
    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")

    def announce(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    announce("Analyzing the video and finding likely shot boundaries…")
    result = analyze_video(
        path,
        sample_rate=sample_rate,
        scene_threshold=scene_threshold,
        min_shot_seconds=min_shot_seconds,
        max_analysis_width=max_analysis_width,
    )

    camera_analysis = None
    object_detection = None
    lighting_analysis = None
    shots = result.get("shot_detection", {}).get("shots", [])

    if settings["camera"]:
        announce("Estimating camera-movement candidates…")
        from cinema_os.camera import analyze_camera_movement
        camera_analysis = analyze_camera_movement(
            path,
            sample_rate=sample_rate,
            max_analysis_width=max_analysis_width,
        )
        result["camera_intelligence"] = camera_analysis

    if settings["objects"]:
        announce("Running AI object detection and temporary tracking…")
        from cinema_os.detection import analyze_video_objects
        object_detection = analyze_video_objects(
            path,
            model_id=detection_model,
            device=detection_device,
            confidence_threshold=detection_threshold,
            sample_rate=detection_sample_rate,
            max_analysis_width=max_analysis_width,
            local_files_only=local_model_only,
            shots=shots,
        )
        result["object_detection"] = object_detection

    if settings["lighting"]:
        announce("Measuring shot-level luminance and color…")
        from cinema_os.lighting import analyze_lighting_color
        lighting_analysis = analyze_lighting_color(
            path,
            shots,
            sample_rate=sample_rate,
            max_analysis_width=max_analysis_width,
        )
        result["lighting_intelligence"] = lighting_analysis

    if settings["sequence"]:
        announce("Combining the shot, camera, object, and lighting reports…")
        from cinema_os.sequence import build_sequence_report
        result["sequence_intelligence"] = build_sequence_report(
            result,
            camera_analysis=camera_analysis,
            object_detection=object_detection,
            lighting_analysis=lighting_analysis,
        )

    result["studio_run"] = {
        "preset": preset,
        "layers_enabled": {
            "base_vision": True,
            "camera_intelligence": bool(settings["camera"]),
            "object_detection": bool(settings["objects"]),
            "lighting_color": bool(settings["lighting"]),
            "sequence_intelligence": bool(settings["sequence"]),
        },
        "execution": "local",
        "status": "experimental",
    }
    announce("Analysis finished.")
    return result

"""Optional local object detection for CINEMA OS.

The default adapter uses a Hugging Face DETR checkpoint. Predictions are
reported as model detections and geometric candidates, not verified subjects.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence
import math


class DetectionDependencyError(RuntimeError):
    """Raised when optional PyTorch/Transformers/Pillow packages are missing."""


class DetectionModelError(RuntimeError):
    """Raised when an object-detection model cannot be loaded or run."""


def _as_list(values: Any) -> list:
    if hasattr(values, "detach"):
        values = values.detach().cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def _region(x: float, y: float) -> str:
    horizontal = "left" if x < (1.0 / 3.0) else "right" if x >= (2.0 / 3.0) else "center"
    vertical = "top" if y < (1.0 / 3.0) else "bottom" if y >= (2.0 / 3.0) else "middle"
    return f"{vertical}_{horizontal}"


def serialize_detections(
    boxes: Any,
    scores: Any,
    labels: Any,
    id2label: Mapping[Any, str],
    *,
    width: int,
    height: int,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Convert detector outputs to portable, normalized JSON-friendly records."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    box_list, score_list, label_list = _as_list(boxes), _as_list(scores), _as_list(labels)
    if not (len(box_list) == len(score_list) == len(label_list)):
        raise ValueError("boxes, scores, and labels must have matching lengths")

    output: list[dict[str, Any]] = []
    for box, score, label_id in zip(box_list, score_list, label_list):
        confidence = float(score)
        if not math.isfinite(confidence) or confidence < threshold:
            continue
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = (float(value) for value in box)
        x1 = min(float(width), max(0.0, x1))
        x2 = min(float(width), max(0.0, x2))
        y1 = min(float(height), max(0.0, y1))
        y2 = min(float(height), max(0.0, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(label_id)
        class_name = id2label.get(class_id, id2label.get(str(class_id), f"class_{class_id}"))
        center_x, center_y = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
        area_fraction = ((x2 - x1) * (y2 - y1)) / float(width * height)
        output.append({
            "class_id": class_id,
            "class_name": str(class_name),
            "confidence": round(confidence, 5),
            "box_xyxy_pixels": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "box_xyxy_normalized": [round(x1 / width, 6), round(y1 / height, 6),
                                    round(x2 / width, 6), round(y2 / height, 6)],
            "center_normalized": [round(center_x, 6), round(center_y, 6)],
            "area_fraction": round(area_fraction, 6),
            "frame_region": _region(center_x, center_y),
            "person_candidate": str(class_name).strip().lower() == "person",
        })
    output.sort(key=lambda item: item["confidence"], reverse=True)
    return output


class DetrObjectDetector:
    """Local DETR object detector using the Apache-2.0 facebook/detr-resnet-50 model."""

    def __init__(
        self,
        model_id: str = "facebook/detr-resnet-50",
        *,
        device: str = "auto",
        confidence_threshold: float = 0.5,
        local_files_only: bool = False,
    ) -> None:
        if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            from PIL import Image  # noqa: F401 - confirm optional image backend is available
        except ImportError as exc:
            raise DetectionDependencyError(
                'Object detection requires PyTorch, Transformers, and Pillow. First install a PyTorch build for your platform from https://pytorch.org/get-started/locally/; then run: '
                'python -m pip install -e ".[detection]"'
            ) from exc

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise DetectionModelError("CUDA was requested but PyTorch cannot access a CUDA device.")
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        self.model_id = model_id
        self.confidence_threshold = confidence_threshold
        self._torch = torch
        try:
            self.processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_files_only)
            self.model = AutoModelForObjectDetection.from_pretrained(model_id, local_files_only=local_files_only, use_safetensors=True)
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise DetectionModelError(
                f"Could not load detector model '{model_id}' on {self.device}: {exc}"
            ) from exc

    def __call__(self, frame_bgr: Any) -> list[dict[str, Any]]:
        try:
            import cv2
            from PIL import Image
            height, width = frame_bgr.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                outputs = self.model(**inputs)
            target_sizes = self._torch.tensor([(height, width)], device=self.device)
            result = self.processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=self.confidence_threshold,
            )[0]
            return serialize_detections(
                result["boxes"], result["scores"], result["labels"],
                self.model.config.id2label,
                width=width, height=height, threshold=self.confidence_threshold,
            )
        except Exception as exc:
            raise DetectionModelError(f"Object detection inference failed: {exc}") from exc


def _resize(frame, max_width: int):
    import cv2
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)


def _frame_summary(frame_index: int, timestamp: float, detections: list[dict[str, Any]]) -> dict[str, Any]:
    people = [item for item in detections if item["person_candidate"]]
    largest_person = max(people, key=lambda item: item["area_fraction"], default=None)
    largest_object = max(detections, key=lambda item: item["area_fraction"], default=None)
    return {
        "frame_index": frame_index,
        "timestamp_seconds": round(timestamp, 4),
        "detection_count": len(detections),
        "detections": detections,
        "largest_person_box_candidate": largest_person,
        "largest_object_box_candidate": largest_object,
        "selection_note": "Largest bounding box is only a geometric candidate, not a semantic primary-subject decision.",
    }


def _summarize_shots(frames: list[dict[str, Any]], shots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    last_shot_end = float(shots[-1]["end_seconds"]) if shots else None
    for shot in shots:
        start = float(shot["start_seconds"])
        end = float(shot["end_seconds"])
        samples = [
            frame for frame in frames
            if start <= frame["timestamp_seconds"] < end
            or (frame["timestamp_seconds"] == end and end == last_shot_end)
        ]
        counts: Counter[str] = Counter()
        person_boxes = []
        for sample in samples:
            for detection in sample["detections"]:
                counts[detection["class_name"]] += 1
                if detection["person_candidate"]:
                    person_boxes.append(detection)
        summaries.append({
            "shot_number": shot.get("shot_number"),
            "start_seconds": start,
            "end_seconds": end,
            "sampled_frames": len(samples),
            "person_detected_in_samples": any(frame["largest_person_box_candidate"] is not None for frame in samples),
            "person_box_observations": len(person_boxes),
            "largest_person_box_observed": max(person_boxes, key=lambda item: item["area_fraction"], default=None),
            "class_detection_observations": dict(counts),
        })
    return summaries


def analyze_video_objects(
    file_path: str | Path,
    *,
    detector: Any | None = None,
    model_id: str = "facebook/detr-resnet-50",
    device: str = "auto",
    confidence_threshold: float = 0.5,
    sample_rate: float = 0.5,
    max_analysis_width: int = 640,
    local_files_only: bool = False,
    shots: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run object detection on sampled frames and optionally summarize per shot."""
    import cv2

    path = Path(file_path).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and greater than zero")
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if max_analysis_width < 96:
        raise ValueError("max_analysis_width must be at least 96 pixels")
    if detector is None:
        detector = DetrObjectDetector(
            model_id, device=device, confidence_threshold=confidence_threshold,
            local_files_only=local_files_only,
        )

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

    stride = max(1, int(round(fps / sample_rate)))
    frames: list[dict[str, Any]] = []
    frame_index = 0
    actual_shape = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                analyzed = _resize(frame, max_analysis_width)
                actual_shape = (int(analyzed.shape[1]), int(analyzed.shape[0]))
                detections = detector(analyzed)
                frames.append(_frame_summary(frame_index, frame_index / fps, detections))
            frame_index += 1
    finally:
        capture.release()
    if not frames:
        raise VideoAnalysisError("No decodable video frames were found for object detection.")

    class_counts: Counter[str] = Counter()
    person_frames = 0
    total_detections = 0
    for sample in frames:
        total_detections += sample["detection_count"]
        if sample["largest_person_box_candidate"] is not None:
            person_frames += 1
        class_counts.update(detection["class_name"] for detection in sample["detections"])

    result = {
        "status": "experimental",
        "model": getattr(detector, "model_id", model_id),
        "device": getattr(detector, "device", "injected-detector"),
        "confidence_threshold": confidence_threshold,
        "input": {
            "file_name": path.name,
            "resolution": {"width": width, "height": height},
            "fps": round(fps, 4),
            "frame_count_reported": frame_count,
        },
        "sampling": {
            "requested_frames_per_second": sample_rate,
            "actual_frames_per_second": round(fps / stride, 4),
            "sampled_frames": len(frames),
            "analysis_resolution": {"width": actual_shape[0], "height": actual_shape[1]},
        },
        "summary": {
            "total_detection_observations": total_detections,
            "frames_with_person_candidate": person_frames,
            "class_detection_observations": dict(class_counts),
        },
        "frames": frames,
        "limitations": [
            "The default DETR checkpoint is trained for COCO object categories, not film-specific subject roles.",
            "A detected person is not necessarily the narrative subject or intended point of attention.",
            "The largest bounding box is a geometric candidate, not identity tracking or subject ranking.",
            "Detections can fail under occlusion, unusual framing, motion blur, low light, or out-of-domain imagery.",
        ],
    }
    if shots is not None:
        result["shot_summaries"] = _summarize_shots(frames, shots)
    return result


from cinema_os.vision import VideoAnalysisError  # noqa: E402

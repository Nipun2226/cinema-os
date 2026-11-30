# Changelog

## 0.4.0 — Camera and shot intelligence prototype

- Add global affine image-motion estimation using sparse Lucas–Kanade flow and RANSAC.
- Add pan, tilt, zoom, roll, and low-motion candidate labels.
- Add optional camera-intelligence pass and CLI controls.
- Add same-class temporal detection association using IoU and normalized center distance.
- Add temporary track IDs, observation trajectories, track summaries, and person-size-in-frame hints.
- Add synthetic camera-motion and tracking tests.
- Document that camera labels, temporary tracks, and framing hints are heuristic and not authoritative.

## 0.3.0 — Optional object-detection layer

- Add an optional Hugging Face DETR object-detection adapter.
- Add normalized bounding boxes, confidence values, class labels, and coarse frame-region summaries.
- Add person/object geometric candidates and per-shot detection summaries.
- Add opt-in CLI flags for model, device, confidence threshold, and sampling rate.
- Keep model weights out of the repository and use safetensors where available.
- Document PyTorch installation separately for platform-specific CPU/CUDA builds.
- Add injected-detector tests so CI does not download model weights.

## 0.2.0 — Cinematic Vision Engine prototype

- Add local video analysis using OpenCV.
- Add configurable frame sampling and still-frame extraction.
- Add heuristic shot-boundary detection from HSV histogram distance.
- Add sparse optical-flow measurements as an apparent image-motion proxy.
- Add 3×3 edge-activity composition diagnostics and grayscale luminance metrics.
- Add versioned JSON reports, technical limitations, and synthetic media tests.
- Add optional `vision` dependencies and CI coverage across Python 3.10–3.12.

All visual analysis in these releases is experimental.

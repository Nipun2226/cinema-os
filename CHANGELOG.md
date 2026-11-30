# Changelog

## 0.3.0 — Optional object-detection layer

- Add an optional Hugging Face DETR object-detection adapter.
- Add normalized bounding boxes, confidence values, class labels, and coarse frame-region summaries.
- Add person/object geometric candidates and per-shot detection summaries.
- Add opt-in CLI flags for model, device, confidence threshold, and sampling rate.
- Keep model weights out of the repository and use safetensors where available.
- Document PyTorch installation separately for platform-specific CPU/CUDA builds.
- Add injected-detector tests so CI does not download model weights.

This is an experimental object-detection layer, not subject identity tracking or semantic film understanding.

## 0.2.0 — Cinematic Vision Engine prototype

- Add local video analysis using OpenCV.
- Add configurable frame sampling and still-frame extraction.
- Add heuristic shot-boundary detection from HSV histogram distance.
- Add sparse optical-flow measurements as an apparent image-motion proxy.
- Add 3×3 edge-activity composition diagnostics and grayscale luminance metrics.
- Add versioned JSON reports, technical limitations, and synthetic media tests.
- Add optional `vision` dependencies and CI coverage across Python 3.10–3.12.

All visual analysis in this release is experimental.

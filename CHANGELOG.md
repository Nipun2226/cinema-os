# Changelog

## 0.7.0 — CINEMA OS Studio local dashboard

- Add a local browser UI with Quick scan, Director review, and Full AI analysis presets.
- Add local video preview, run-stage status, shot tables, lighting/color charts, and JSON downloads.
- Add a pipeline orchestration helper and tests for preset selection.
- Add an isolated Windows one-click launcher and dark dashboard theme.
- Add setup and troubleshooting documentation; keep optional PyTorch detection separate.

## 0.6.0 — Lighting and color continuity prototype

- Add display-referred RGB channel, HSV saturation, and colorfulness metrics.
- Add an opt-in video pass that builds per-shot luminance and color profiles.
- Add adjacent-shot luminance, saturation, and RGB channel deltas.
- Integrate lighting/color profiles and continuity cues into the sequence report.
- Add `--lighting-intelligence` and `--lighting-sample-rate` CLI options.
- Add synthetic tests and document interpretation limits.

## 0.5.0 — Sequence intelligence prototype

- Add shot-wise fusion of existing base, camera-motion, and object-detection measurements.
- Exclude camera frame pairs that span detected shot boundaries from per-shot camera summaries.
- Add adjacent-shot detected-class overlap and camera-candidate comparison cues.
- Surface cross-cut temporary track-ID overlap as a tracker diagnostic, not actor identity evidence.
- Add the `--sequence-intelligence` CLI option and synthetic report tests.
- Document limitations around heuristic shot boundaries, detector outputs, and continuity cues.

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

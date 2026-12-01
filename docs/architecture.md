# Architecture Proposal

This document separates implemented prototype components from capabilities still under research.

## High-level flow

```text
Creative brief / script / references
                |
                v
       CINEMA OS Studio UI
                |
                v
       Director interface
                |
                v
       Project representation
                |
       +--------+-----------+
       |          |         |
       v          v         v
    Base CV   Camera CV  Optional detector
       |          |         |
       +----------+---------+
                  |
                  v
        Structured analysis report
                  |
                  v
       Sequence intelligence (v0.6)
                  |
                  v
       Cinematic reasoning (planned)
                  |
                  v
       Task / agent orchestration (planned)
                  |
                  v
       Human review and approval
```

## Implemented components

### Local Studio interface (v0.7)

A local Streamlit dashboard provides file upload and preview, analysis presets, sampling/device controls, stage status, shot tables, lighting/color charts, technical summaries, and JSON export. A Windows batch launcher creates a dedicated virtual environment and starts the server on `127.0.0.1`. The UI is a local control surface; the underlying analyzers remain modular Python functions.

### Base computer vision

1. Sample local video frames using OpenCV.
2. Detect likely visual cuts using HSV histogram distance.
3. Estimate apparent inter-frame image motion using sparse Lucas–Kanade optical flow.
4. Summarize edge activity over a 3×3 grid.
5. Calculate grayscale luminance and clipping statistics.
6. Export a versioned JSON report and optionally extract still frames.

### Optional object detection

1. Load a pretrained DETR object-detection model through Transformers.
2. Run detection at a configurable frame sample rate in a second video pass.
3. Return class labels, confidence values, pixel and normalized bounding boxes, centers, and coarse frame regions.
4. Summarize detection observations within base-pipeline shot intervals.

### v0.4 camera intelligence

1. Track sparse visual features between sample frames.
2. Estimate a partial affine transform using RANSAC.
3. Report translation, approximate scale change, rotation, and inlier ratio.
4. Emit pan/tilt/zoom/roll/locked-off candidates with explicit limitations.

The camera labels are inferred from global image motion. They are not physical camera telemetry and can be invalidated by foreground motion, parallax, rolling shutter, stabilization, or cuts.

### v0.4 temporal object association

Detections of the same class are linked across adjacent sampled frames using greedy IoU and normalized center-distance matching. Tracks contain temporary IDs and box trajectories. This is not an appearance-embedding system or identity recognition; IDs may fragment or switch.

Person-box height is reported as a relative size-in-frame hint. It is not a standardized cinematic shot-size classification.

### v0.5 sequence intelligence

The sequence layer consumes the base shot intervals and optionally attaches camera-motion measurements and object-detection observations whose timestamps fall inside each shot. Camera frame pairs that cross a detected cut are excluded from per-shot estimates. Adjacent-shot cues compare detected class sets and camera-movement candidates; shared temporary track IDs across a cut are surfaced only as a tracker diagnostic. This is descriptive report fusion, not semantic scene understanding, actor continuity, or an editorial recommendation.

### v0.6 lighting and color continuity

An opt-in second pass samples grayscale luminance, clipping fractions, display-referred RGB channel means, HSV saturation, and a colorfulness heuristic. Values are aggregated by detected shot and compared across adjacent shots as signed image-statistic deltas. The measurements cannot distinguish lighting changes from scene-content changes, exposure, white balance, encoding, or grading. They do not infer physical lighting direction or color temperature.

## Planned component boundaries

- **Director:** project input, creative constraints, approvals, and review.
- **Media:** ingestion, metadata, sampling, and frame extraction.
- **Vision:** image-level measurements and evaluated model adapters.
- **Intelligence:** reasoning over shot and sequence context.
- **Agents:** narrow task-specific workers with explicit inputs and outputs.
- **Workflow:** orchestration, provenance, state, and tool adapters.
- **Runtime:** model loading, device selection, and service lifecycle.

## Design constraints

1. Keep model-provider integrations behind replaceable adapters.
2. Store structured project metadata separately from source media.
3. Track provenance for source assets and generated outputs.
4. Make autonomous actions permissioned and auditable.
5. Keep GPU-intensive processing out of latency-sensitive UI paths.
6. Preserve measurement limitations and uncertainty in machine-readable reports.
7. Benchmark on licensed, representative footage before claiming production readiness.

# Architecture Proposal

This document separates implemented prototype components from capabilities still under research.

## High-level flow

```text
Creative brief / script / references
                |
                v
       Director interface
                |
                v
       Project representation
                |
       +--------+-----------+
       |                    |
       v                    v
 Base CV pipeline     Optional detector
       |                    |
       +----------+---------+
                  |
                  v
        Structured shot report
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

### Base v0.2 computer vision

1. Sample local video frames using OpenCV.
2. Detect likely visual cuts using HSV histogram distance.
3. Estimate apparent inter-frame image motion using sparse Lucas–Kanade optical flow.
4. Summarize edge activity over a 3×3 grid.
5. Calculate grayscale luminance and clipping statistics.
6. Export a versioned JSON report and optionally extract still frames.

### Optional v0.3 object detection

1. Load a pretrained DETR object-detection model through Transformers.
2. Run detection at a configurable frame sample rate in a second video pass.
3. Return class labels, confidence values, pixel and normalized bounding boxes, centers, and coarse frame regions.
4. Summarize detection observations within base-pipeline shot intervals.

The default checkpoint is trained on COCO object categories. A detected person is not necessarily the narrative subject. The system does not yet perform identity tracking, subject re-identification, or director-intent inference.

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

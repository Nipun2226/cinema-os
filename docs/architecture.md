# Architecture Proposal

This document describes the intended architecture and distinguishes the v0.2 prototype from capabilities still under research.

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
       +--------+---------+
       |                  |
       v                  v
  Vision pipeline   Cinematic reasoning
       |                  |
       +--------+---------+
                |
                v
       Task / agent orchestration
                |
                v
    Human review and approval gates
                |
                v
      Workflow adapters / exports
```

## Implemented v0.2 vision slice

The current Python package implements a local video-analysis utility:

1. Open a video using OpenCV and sample frames at a configurable rate.
2. Detect likely visual cuts using HSV histogram distance.
3. Estimate apparent inter-frame motion using sparse Lucas–Kanade optical flow.
4. Summarize edge density over a 3×3 grid.
5. Calculate grayscale luminance and clipping statistics.
6. Export a versioned JSON report and optionally extract still frames.

These are classical-computer-vision heuristics. They are not trained semantic models and do not reliably separate camera movement from subject movement.

## Planned component boundaries

- **Director:** project input, creative constraints, approvals, and review.
- **Media:** ingestion, technical metadata, sampling, and frame extraction.
- **Vision:** image-level visual measurements and evaluated model adapters.
- **Intelligence:** reasoning over shot and sequence context.
- **Agents:** narrow task-specific workers with explicit inputs and outputs.
- **Workflow:** orchestration, provenance, state, and tool adapters.
- **Runtime:** model loading, device selection, and service lifecycle.

## Design constraints

1. Keep model-provider integrations behind adapters.
2. Store structured project metadata separately from source media.
3. Track provenance for source assets and model-generated outputs.
4. Make autonomous actions permissioned and auditable.
5. Keep GPU-intensive processing out of latency-sensitive UI paths.
6. Define interfaces and tests before implementing complex agents.
7. Preserve measurement limitations and uncertainty in machine-readable reports.

The next research step is to evaluate this baseline against manually annotated, rights-cleared footage before adding more ambitious semantic models.

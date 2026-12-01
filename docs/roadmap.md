# Roadmap

The roadmap is directional. A checked item means repository work exists; it does not imply production readiness or validated model quality.

## Phase 0 — Foundations

- [x] Create public repository and project documentation.
- [x] Define initial project scope and terminology.
- [x] Establish Python package, CLI, and test workflow.
- [x] Document supported setup and dataset-rights principles.

## Phase 1 — Local media prototype

- [x] Add local video ingestion and frame sampling.
- [x] Add still-frame extraction.
- [x] Add histogram-based likely shot-boundary detection.
- [x] Add optical-flow image-motion measurements.
- [x] Add 3×3 edge-activity and luminance diagnostics.
- [x] Emit versioned JSON reports and synthetic media tests.
- [ ] Benchmark shot detection against manually annotated, rights-cleared footage.
- [ ] Measure performance and memory use on representative 1080p/4K footage.

## Phase 2 — Cinematic understanding

- [x] Add optional pretrained object detection with confidence and bounding boxes.
- [x] Add frame-region and per-shot detection summaries.
- [x] Add baseline temporal detection association with explicit tracking caveats.
- [x] Add global affine camera-movement candidates with synthetic pan tests.
- [x] Add person-box relative size-in-frame hints.
- [ ] Add a rights-cleared evaluation set and measure class-specific precision/recall.
- [ ] Evaluate track fragmentation and identity switches on labeled footage.
- [ ] Measure camera-movement candidate accuracy across controlled camera moves.
- [ ] Add pose/face/visible-body-part analysis before claiming cinematic shot-size classification.
- [ ] Compare motion estimates with labeled camera-movement and subject-movement examples.
- [x] Add sampled per-shot luminance and display-referred color profiles with adjacent-shot deltas (v0.6 prototype).
- [ ] Validate lighting/color measurements against controlled, manually annotated reference footage.
- [x] Add an initial shot-wise sequence report and adjacent-shot continuity cues (v0.5 prototype).
- [ ] Validate sequence cues against manually annotated, rights-cleared footage.
- [ ] Publish reproducible error analyses.

## Phase 3 — Director workflows

- [x] Add a local filmmaker dashboard with analysis presets and report export (v0.7).
- [x] Add a Windows one-click environment setup and launcher.

- [x] Define an initial machine-readable shot representation for analysis reports.
- [ ] Define persistent project and scene representations across multiple source clips.
- [ ] Prototype brief-to-shot-plan assistance.
- [ ] Support references, constraints, and creative approvals.
- [ ] Measure usefulness with real filmmaking tasks.

## Phase 4 — Agent orchestration

- [ ] Define narrow agent responsibilities and contracts.
- [ ] Add observable orchestration and failure handling.
- [ ] Add permission gates for tools and external actions.
- [ ] Evaluate bounded autonomous workflows.

## Phase 5 — Platform

- [ ] Package a stable local runtime.
- [ ] Add optional provider and workflow integrations.
- [ ] Publish reproducible benchmarks and limitations.
- [ ] Explore deployment for teams and studios.

## Prioritization rule

Prefer one narrow, measurable workflow that works reliably over a broad collection of disconnected demos.

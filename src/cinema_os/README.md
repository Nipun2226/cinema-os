# CINEMA OS Python package

The package includes local media inspection, the v0.2 classical-computer-vision pipeline, optional v0.3 object detection, and v0.4 camera/temporal intelligence utilities.

## Available

- Basic media metadata and optional FFmpeg `ffprobe` output.
- Video analysis using histogram-based visual-cut heuristics.
- Sparse optical flow as an apparent image-motion proxy.
- 3×3 edge-activity and grayscale luminance summaries.
- Still-frame extraction at regular time intervals.
- Optional local DETR detection with normalized boxes and frame summaries.
- Temporary same-class detection tracks using IoU and center-distance association.
- Global affine movement candidates using sparse optical flow and RANSAC.

These components are experimental. They do not provide story understanding, person identity recognition, authoritative camera telemetry, or standardized cinematic shot-size classification.

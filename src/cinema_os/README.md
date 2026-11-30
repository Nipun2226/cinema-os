# CINEMA OS Python package

The package includes local media inspection, the v0.2 classical-computer-vision pipeline, and optional v0.3 object detection.

## Base vision

- Basic media metadata and optional FFmpeg `ffprobe` output.
- Video analysis using histogram-based visual-cut heuristics.
- Sparse optical flow as an apparent image-motion proxy.
- 3×3 edge-activity and grayscale luminance summaries.
- Still-frame extraction at regular time intervals.

## Optional object detection

- Local pretrained DETR model via Hugging Face Transformers.
- Class labels, confidence values, bounding boxes, normalized centers, and coarse frame-region labels.
- Frame-level and shot-level detection observation summaries.

Object detection is not identity tracking or narrative subject recognition. The base classical-CV pipeline works without the detector dependencies or model weights.

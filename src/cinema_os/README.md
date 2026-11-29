# CINEMA OS Python package

The package includes a small local media-inspection command and the experimental v0.2 cinematic vision pipeline.

## Available now

- Inspect basic file metadata and optional FFmpeg `ffprobe` output.
- Analyze video using histogram-based visual-cut heuristics.
- Measure sparse optical flow as an apparent image-motion proxy.
- Compute 3×3 edge-activity and luminance summaries.
- Extract still frames at regular time intervals.

The vision pipeline uses classical computer vision. It does not currently perform semantic scene understanding, identify subjects, recognize lenses, or judge artistic quality.

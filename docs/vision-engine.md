# Cinematic Vision Engine

## Scope

The base video-analysis pipeline is a local, classical-computer-vision prototype. It does not use a trained vision-language model and does not claim to understand narrative intent, recognize lenses, or judge artistic quality. Optional object detection is documented separately in [object-detection.md](object-detection.md).

## Capabilities

### Video ingestion and frame sampling

OpenCV reads supported local video files. The base analysis loop keeps the current and previous resized sample frames in memory. The requested sample rate is converted to a frame stride using the video's reported FPS. This is a practical sampling rate, not an exact timestamp schedule for variable-frame-rate media.

### Shot-boundary heuristic

Each sampled frame is converted to HSV and represented by a normalized hue/saturation histogram. The Bhattacharyya distance between consecutive sample histograms is compared with a configurable threshold. Large distances are recorded as likely visual transitions, subject to a minimum time between boundaries.

This can miss short shots between samples. Flashes, abrupt lighting changes, fast motion, fades, and similar-looking adjacent shots can produce false positives or negatives. These are likely visual transitions, not verified edits or semantic scene changes.

### Apparent image-motion proxy

Sparse Lucas–Kanade optical flow tracks image features between sampled frames. Median point displacement is reported in pixels and normalized by image diagonal and elapsed time.

This measures apparent image motion. It cannot reliably separate camera movement from subject motion, parallax, stabilization, zoom, or rolling shutter. Direction labels describe image flow, not a definitive pan/tilt instruction.

### Composition activity map

Canny edge density is calculated independently across a 3×3 image grid. This reports where edge activity is concentrated. It is not object detection, saliency, subject placement, a rule-of-thirds score, or an aesthetic judgment.

### Lighting metrics

The engine reports grayscale luminance mean, median, standard deviation, percentiles, a percentile range, and approximate clipped shadow/highlight fractions. These statistics do not measure sensor exposure, scene-referred dynamic range, color temperature, lighting direction, or creative intent.

## Installation

```bash
python -m pip install -e ".[vision]"
```

For tests:

```bash
python -m pip install -e ".[vision,dev]"
python -m pytest
```

FFmpeg is optional because OpenCV decodes supported files directly. Installing FFmpeg is useful for broader codec support and separate technical inspection with `ffprobe`.

## Commands

```bash
cinema-os analyze "input.mp4"
cinema-os analyze "input.mp4" --output "reports/input-analysis.json"
cinema-os analyze "input.mp4" --sample-rate 2 --scene-threshold 0.55 --min-shot-seconds 1.0
cinema-os extract-frames "input.mp4" --interval 2 --output-dir "frames"
```

## Output contract

Base reports use schema identifier `cinema-os.analysis.v0.2`. The object-detection subreport uses `status: experimental` and is attached under `object_detection` when `--detect-objects` is supplied. See [object-detection.md](object-detection.md).

## Evaluation priorities

1. Build a rights-cleared annotated test set with known edit points.
2. Measure cut detection precision/recall at multiple sampling rates and thresholds.
3. Compare motion estimates against labeled camera and subject movement.
4. Validate lighting metrics against chart-based and exposure-controlled footage.
5. Evaluate object detection separately for relevant classes, camera conditions, and shot types.

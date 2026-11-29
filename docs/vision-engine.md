# Cinematic Vision Engine v0.2

## Scope

The v0.2 vision engine is a local, classical-computer-vision prototype. It does not use a trained vision-language model and does not claim to understand narrative intent, identify a subject, recognize a lens, or judge artistic quality.

## Capabilities

### Video ingestion and frame sampling

OpenCV reads supported local video files. The analysis loop keeps only the current and previous resized sample frame in memory. The requested sample rate is converted to a frame stride using the video's reported FPS. This is a practical sampling rate, not a guarantee of an exact timestamp schedule for variable-frame-rate media.

### Shot-boundary heuristic

Each sampled frame is converted to HSV and represented by a normalized 2D hue/saturation histogram. The Bhattacharyya distance between consecutive sample histograms is compared with a configurable threshold. Large distances are recorded as likely visual transitions, subject to a minimum time between boundaries.

This can miss short shots between samples. Flashes, abrupt lighting changes, fast motion, fades, and similar-looking adjacent shots can produce false positives or negatives. The output calls these detected transitions, not verified edits or semantic scene changes.

### Apparent image-motion proxy

Sparse Lucas–Kanade optical flow tracks image features between sampled frames. Median point displacement is reported in pixels and normalized by image diagonal and elapsed time.

The measurement is apparent image motion. It cannot reliably separate camera movement from subject motion, parallax, stabilization, zoom, or rolling shutter. Direction labels describe image flow, not a definitive pan/tilt instruction.

### Composition activity map

Canny edge density is calculated independently across a 3×3 image grid. This reports where edge activity is concentrated. It is not object detection, saliency, subject placement, a rule-of-thirds score, or an aesthetic judgment.

### Lighting metrics

The engine reports grayscale luminance mean, median, standard deviation, percentiles, a percentile range, and approximate clipped shadow/highlight fractions. These statistics do not measure sensor exposure, scene-referred dynamic range, color temperature, lighting direction, or creative intent.

## Installation

Install the optional vision dependencies from the repository root:

```bash
python -m pip install -e ".[vision]"
```

For tests as well:

```bash
python -m pip install -e ".[vision,dev]"
python -m pytest
```

FFmpeg is optional for this engine because OpenCV decodes supported files directly. Installing FFmpeg is useful for broader codec support and separate technical inspection with `ffprobe`.

## Commands

Analyze a video and print a JSON report:

```bash
cinema-os analyze "input.mp4"
```

Write the report to disk:

```bash
cinema-os analyze "input.mp4" --output "reports/input-analysis.json"
```

Tune sampling and cut sensitivity:

```bash
cinema-os analyze "input.mp4" --sample-rate 2 --scene-threshold 0.55 --min-shot-seconds 1.0
```

Extract still frames every two seconds:

```bash
cinema-os extract-frames "input.mp4" --interval 2 --output-dir "frames"
```

## Output contract

Reports use schema identifier `cinema-os.analysis.v0.2`. The output contains input metadata, sampling settings, likely shot boundaries, per-pair image-motion measurements, a 3×3 edge-activity grid, luminance measurements, and limitations. Consumers should check `analysis_method` and the limitation text before treating any field as a creative fact.

## Next research work

1. Build a small, rights-cleared annotated test set with known edit points.
2. Measure cut detection precision/recall at multiple sampling rates and thresholds.
3. Compare the image-motion proxy against labeled tripod, pan, tilt, dolly, handheld, and subject-motion examples.
4. Add a separately evaluated subject/saliency model before making subject-position claims.
5. Validate lighting metrics against chart-based and exposure-controlled footage.

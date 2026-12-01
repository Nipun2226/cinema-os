# Lighting and Color Analysis — v0.6

CINEMA OS v0.6 adds an opt-in second pass for timestamped, display-referred image statistics. It uses the existing OpenCV/NumPy vision dependencies and downloads no models.

## Run it

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --lighting-intelligence --output "reports\lighting.json"
```

Include the lighting profiles in shot-level and adjacent-shot analysis:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --lighting-intelligence --sequence-intelligence --output "reports\lighting-sequence.json"
```

By default the lighting pass uses the base `--sample-rate`. Override it with `--lighting-sample-rate 1` to sample once per second.

## Measurements

- Grayscale mean, median, standard deviation, 5th/95th percentiles, and percentile range.
- Shadow and highlight clipping fractions based on fixed 8-bit thresholds.
- Display-referred RGB channel means.
- HSV mean/median saturation and fraction of high-saturation pixels.
- A global colorfulness heuristic based on RGB channel differences.
- Per-shot medians and within-shot ranges, plus adjacent-shot signed deltas.

## What this does not tell you

These values cannot reliably isolate physical lighting from scene content, camera exposure, white balance, encoding, or color grading. RGB channel means are not a color-temperature meter. The module does not infer key/fill direction, source size, contrast ratio in scene-referred units, lens, camera profile, or creative intent.

An apparent luminance or color discontinuity should be reviewed against the footage and camera metadata before making a correction. The thresholds are descriptive measurements, not an automated grade or pass/fail judgment.

## Evaluation still required

Test under controlled conditions with a color chart, gray card, stable exposure, known camera settings, and intentional lighting changes. Then measure repeatability across codecs, resolutions, log/gamma encodings, and mixed-light scenes before using these statistics as production diagnostics.

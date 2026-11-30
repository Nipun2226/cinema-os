# Sequence Intelligence — v0.5

CINEMA OS v0.5 adds a shot-wise report that fuses measurements produced by the existing analysis layers.

## Run it

Base shot intervals only:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --sequence-intelligence --output "reports\sequence.json"
```

With camera-motion candidates:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --camera-intelligence --sequence-intelligence --output "reports\sequence.json"
```

With object detection and camera-motion candidates:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --camera-intelligence --detect-objects --sequence-intelligence --detection-device cuda --output "reports\sequence.json"
```

The feature is opt-in. It does not download a model or add a package dependency.

## Report contents

Each detected shot receives its start/end time and whichever optional measurements are available:

- **Camera motion:** count of frame pairs fully contained in the shot, movement-candidate counts, and medians for normalized translation, RANSAC inlier ratio, scale change, and rotation.
- **Detected entities:** number of sampled frames and detections, class observation counts, person-box observations, relative person-size hints, and temporary track IDs observed.
- **Adjacent-shot cues:** shared and changed detected classes, a class-set Jaccard score, whether the dominant camera candidate changed, and temporary track IDs observed on both sides of the cut.

The JSON schema is `cinema-os.sequence-intelligence.v0.5`.

## Interpretation rules

1. Camera frame pairs that straddle a detected cut are excluded from per-shot camera summaries. A transform fitted across two shots can be meaningless.
2. Class-set Jaccard is a coarse comparison of model-detected labels. It is not a measure of story, subject, or visual continuity.
3. A temporary track ID seen on both sides of a cut is surfaced as a tracker diagnostic. It does not prove that the same actor or object is present.
4. Empty detection results are not interpreted as proof that a shot contains no subject.
5. The report does not infer lens focal length, lighting direction, color temperature, standardized shot size, narrative function, or creative quality.

## What remains unvalidated

The v0.5 layer is a deterministic integration of earlier experimental measurements. It needs evaluation on manually annotated, rights-cleared sequences before it can support dependable editorial decisions. The next meaningful improvement is not a more confident label; it is a labeled evaluation set with precision/recall, tracking fragmentation, cut-boundary error, and human review.

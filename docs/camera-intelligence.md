# Camera Intelligence v0.4

## What this layer measures

The v0.4 camera-intelligence module estimates a global affine transform between sampled frames. It detects image features, tracks them with sparse Lucas–Kanade optical flow, and fits a partial affine model using RANSAC.

The fitted transform reports:
- Global x/y image translation in pixels.
- Approximate uniform scale change.
- Approximate in-plane rotation.
- Number of tracked features and RANSAC inlier ratio.
- A coarse movement candidate based on the dominant global transform.

The CLI enables this second pass with:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --camera-intelligence --camera-sample-rate 2 --output "reports\camera-analysis.json"
```

## Reading the candidate labels

- `pan_left_candidate` / `pan_right_candidate`
- `tilt_up_candidate` / `tilt_down_candidate`
- `zoom_in_candidate` / `zoom_out_candidate`
- `roll_clockwise_candidate` / `roll_counterclockwise_candidate`
- `locked_off_or_low_motion_candidate`
- `complex_or_uncertain_motion`
- `uncertain_low_global_consensus`

These labels describe a global image transform and infer a likely camera move only under a static, background-dominant scene assumption. The direction mapping follows the apparent movement of scene features in the image, which is opposite the camera's pan/tilt direction for a static scene.

## Limitations

This is not camera telemetry and does not prove a physical camera move. The estimate can be wrong when:
- The foreground subject occupies much of the frame or moves independently.
- The camera translates through a 3D scene with substantial parallax.
- Stabilization, rolling shutter, zoom, focus breathing, or lens distortion changes the image.
- The sampled pair crosses a cut, flash, or large exposure change.
- There are too few stable visual features.

The RANSAC inlier ratio is a model-consensus hint, not a calibrated probability that the camera label is correct. Review pairwise timestamps and the base shot-boundary report together.

## Temporal object association

When object detection is enabled, v0.4 associates same-class boxes across adjacent sampled frames using greedy IoU and normalized center-distance matching. Tracks contain temporary IDs, observation timestamps, box trajectories, average model score, and duration.

This is not a person re-identification or appearance-embedding model. IDs can fragment or switch when people cross, occlude, leave the frame, or move significantly between low-rate samples. The default detector sample rate (0.5 FPS) is particularly sparse for tracking.

A `person_size_in_frame_hint` summarizes the height of a detected person box relative to frame height:
- `small_person_in_frame`
- `medium_person_in_frame`
- `large_person_in_frame`
- `person_fills_or_is_cropped_by_frame`

These are geometric descriptions only. They are **not** standardized cinematic shot sizes such as wide shot, medium shot, or close-up. Reliable shot-size classification needs additional evidence such as pose/landmarks, face scale, visible body parts, occlusion, and scene context.

## Next evaluation work

1. Build a licensed, annotated set of controlled pan, tilt, roll, zoom, locked-off, dolly, handheld, and subject-motion clips.
2. Measure camera-movement candidate accuracy and uncertainty.
3. Evaluate track fragmentation, ID switches, and missed detections at multiple sample rates.
4. Compare person-size hints with human-annotated framing labels before proposing cinematic shot-size classes.

# CINEMA OS

**An AI-native filmmaking operating system.**

CINEMA OS is an early-stage research and development project exploring how AI can understand, assist with, and eventually orchestrate the filmmaking process. The aim is to move beyond isolated video generation toward connected cinematic workflows: visual analysis, shot planning, continuity, lighting, editing, and creative intent.

> **Status: v0.6 experimental prototype.** The project combines classical computer-vision measurements, optional pretrained object detection, and global image-motion estimation. These components do not yet understand narrative intent or prove physical camera moves.

## v0.6 capabilities

- Local video ingestion and configurable frame sampling.
- Likely shot-boundary detection using HSV histogram distance.
- Sparse optical-flow measurements as an apparent image-motion proxy.
- Global affine/RANSAC image-motion analysis with pan/tilt/zoom/roll candidates.
- A 3×3 edge-activity grid and grayscale luminance diagnostics.
- Optional local DETR object detection with labels, confidence values, normalized boxes, and frame-region summaries.
- Lightweight same-class temporal box association with temporary track IDs.
- Person-size-in-frame hints based on relative bounding-box height.
- Per-shot fusion of shot intervals, within-shot camera-motion candidates, and object observations.
- Adjacent-shot comparison cues for detected-class overlap and camera-candidate changes.
- Opt-in per-shot luminance, RGB-channel, saturation, and colorfulness profiles with adjacent-shot image-statistic deltas.
- Still-frame extraction and machine-readable JSON reports.

Camera labels are candidates inferred from image motion, not physical camera telemetry. Temporary object tracks are not identity recognition. Person-size hints are not standardized cinematic shot-size labels.

## Quick start — Windows 11

Python 3.10 or newer is required. From PowerShell:

```powershell
git clone https://github.com/Nipun2226/cinema-os.git
cd cinema-os
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[vision,dev]"
python -m pytest
```

### Optional object detection

Install a PyTorch build compatible with your Python/CUDA setup using the official [PyTorch install selector](https://pytorch.org/get-started/locally/). Then:

```powershell
python -m pip install -e ".[vision,detection,dev]"
```

The default model is [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50), pretrained for COCO object detection. Model weights download on first use and are cached locally.

## Analyze a video

Base analysis:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --output "reports\scene-analysis.json"
```

Add camera-movement candidates:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --camera-intelligence --camera-sample-rate 2 --output "reports\camera-analysis.json"
```

Add object detection and temporal box tracks:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --detect-objects --detection-device cuda --detection-sample-rate 0.5 --output "reports\scene-analysis.json"
```

Run all available layers, including the v0.6 sequence report:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --camera-intelligence --detect-objects --sequence-intelligence --detection-device cuda --output "reports\full-analysis.json"
```

Run the lighting/color pass and include it in the sequence report:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --lighting-intelligence --sequence-intelligence --output "reports\lighting-sequence.json"
```

You can tune its sampling rate independently with `--lighting-sample-rate 1` (samples per second). It defaults to the base `--sample-rate`.

The sequence report is also available without optional models:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --sequence-intelligence --output "reports\sequence.json"
```

Useful options:

```powershell
# Tune shot-boundary detection
cinema-os analyze "scene.mp4" --sample-rate 2 --scene-threshold 0.55 --min-shot-seconds 1

# Use CPU for object detection
cinema-os analyze "scene.mp4" --detect-objects --detection-device cpu

# Change detection confidence and sampling
cinema-os analyze "scene.mp4" --detect-objects --detection-threshold 0.65 --detection-sample-rate 1

# Extract still frames
cinema-os extract-frames "scene.mp4" --interval 2 --output-dir "frames"
```

## What the report means

| Report section | Method | Important limitation |
| --- | --- | --- |
| Shot detection | HSV histogram distance | Likely visual cuts, not semantic scenes |
| Motion | Sparse Lucas–Kanade optical flow | Cannot reliably separate camera and subject motion |
| Camera intelligence | Global affine fit with RANSAC | Candidate only; parallax and moving subjects can mislead |
| Composition | Canny edge density in a 3×3 grid | Does not locate a subject or score artistic quality |
| Lighting and color | Luminance, RGB, and HSV pixel statistics | Does not infer color temperature, light direction, or isolate grading from scene content |
| Object detection | DETR trained on COCO | Detects supported classes, not story roles |
| Temporal tracks | Greedy IoU/center association | Temporary IDs can fragment or switch |
| Sequence intelligence | Shot-wise fusion and adjacent-shot cues | Class overlap is not semantic continuity; camera cues remain heuristic |

## Project direction

The long-term product direction has two complementary modes:

- **Director Mode:** Human-led creative workflows with inspectable AI assistance and approval checkpoints.
- **Autonomous Filmmaking Mode:** A research goal for bounded, reviewable agent workflows under human oversight.

The next research priority is evaluation against manually annotated, rights-cleared footage before adding more complex models.

## Data and rights

Do not commit copyrighted films, client footage, private media, personal data, credentials, or large media assets without explicit authorization. Record provenance, license, consent status, and intended use for all datasets.

## Documentation

- [Project vision](docs/vision.md)
- [Proposed architecture](docs/architecture.md)
- [Cinematic Vision Engine](docs/vision-engine.md)
- [Object detection setup and limitations](docs/object-detection.md)
- [Camera intelligence and temporal tracks](docs/camera-intelligence.md)
- [Sequence intelligence](docs/sequence-intelligence.md)
- [Lighting and color analysis](docs/lighting-color.md)
- [Roadmap](docs/roadmap.md)
- [Dataset policy](datasets/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).

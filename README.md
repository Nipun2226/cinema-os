# CINEMA OS

**An AI-native filmmaking operating system.**

CINEMA OS is an early-stage research and development project exploring how AI can understand, assist with, and eventually orchestrate the filmmaking process. The aim is to move beyond isolated video generation toward connected cinematic workflows: visual analysis, shot planning, continuity, lighting, editing, and creative intent.

> **Status: v0.3 experimental prototype.** The base vision engine uses classical computer-vision measurements. Optional object detection adds pretrained COCO object labels and bounding boxes. Neither layer understands narrative intent or reliably identifies the primary subject of a film.

## v0.3 capabilities

- Local video ingestion and configurable frame sampling.
- Likely shot-boundary detection using HSV histogram distance.
- Sparse optical-flow measurements as an apparent image-motion proxy.
- A 3×3 edge-activity grid and grayscale luminance diagnostics.
- Optional local DETR object detection with class labels, confidence values, normalized bounding boxes, frame regions, and shot-level summaries.
- Still-frame extraction and machine-readable JSON reports.

Read [the vision-engine notes](docs/vision-engine.md) and [object-detection guide](docs/object-detection.md) for methods and limitations.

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

This installs the classical-computer-vision pipeline. Object detection is optional and requires PyTorch plus the detection extra.

### Enable local object detection

1. Install a PyTorch build compatible with your Windows/Python/CUDA setup using the official [PyTorch install selector](https://pytorch.org/get-started/locally/). Do not blindly install a CPU-only wheel if you intend to use your NVIDIA GPU.
2. Install the optional detector dependencies:

```powershell
python -m pip install -e ".[vision,detection,dev]"
```

The default checkpoint is [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50), an Apache-2.0 model trained for COCO object detection. Its weights are downloaded from Hugging Face on first use and cached locally. The detector code requests safetensors weights.

## Analyze a video

Base analysis:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --output "reports\scene-analysis.json"
```

Add object detection on a second pass:

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --detect-objects --detection-device cuda --detection-sample-rate 0.5 --output "reports\scene-analysis.json"
```

Useful options:

```powershell
# Use CPU instead of CUDA
cinema-os analyze "scene.mp4" --detect-objects --detection-device cpu

# Change the minimum detection confidence
cinema-os analyze "scene.mp4" --detect-objects --detection-threshold 0.65

# Use only a model that is already present in the Hugging Face cache
cinema-os analyze "scene.mp4" --detect-objects --local-model-only

# Extract still frames every two seconds
cinema-os extract-frames "scene.mp4" --interval 2 --output-dir "frames"
```

Object detection is sampled at 0.5 FPS by default (approximately one frame every two seconds) because DETR is substantially heavier than the base heuristics. Increase this only after measuring speed and memory use on your hardware.

## What the report means

| Report section | Method | Important limitation |
| --- | --- | --- |
| Shot detection | HSV histogram distance | Likely visual cuts, not semantic scenes |
| Motion | Sparse Lucas–Kanade optical flow | Cannot reliably separate camera and subject motion |
| Composition | Canny edge density in a 3×3 grid | Does not locate the subject or score artistic quality |
| Lighting | Grayscale luminance statistics | Does not infer color temperature, sensor exposure, or lighting direction |
| Object detection | DETR trained on COCO | Detects supported object categories, not story roles or narrative subject identity |

The largest detected person/object box is reported only as a geometric candidate. There is no identity tracking or guarantee that it is the director's intended subject.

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
- [Roadmap](docs/roadmap.md)
- [Dataset policy](datasets/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).

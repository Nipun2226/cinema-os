# CINEMA OS

**An AI-native filmmaking operating system.**

CINEMA OS is an early-stage research and development project exploring how AI can understand, assist with, and eventually orchestrate the filmmaking process. The aim is to move beyond isolated video generation toward connected cinematic workflows: visual analysis, shot planning, continuity, lighting, editing, and creative intent.

> **Status: v0.2 experimental prototype.** The current local vision engine uses classical computer-vision measurements. It is not a trained cinematic AI model and does not yet understand story, identify subjects, or make reliable creative judgments.

## v0.2 capabilities

- Local video ingestion and configurable frame sampling.
- Likely shot-boundary detection using HSV histogram distance.
- Sparse optical-flow measurements as an apparent image-motion proxy.
- A 3×3 edge-activity grid as a basic composition diagnostic.
- Grayscale luminance and approximate highlight/shadow clipping statistics.
- Frame extraction to an output directory.
- Machine-readable JSON analysis reports and automated tests.

Read [the vision-engine technical notes](docs/vision-engine.md) for methods, limitations, and evaluation priorities.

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

If PowerShell blocks virtual-environment activation, use `\.venv\Scripts\python.exe -m pip install -e ".[vision,dev]"` and `\.venv\Scripts\python.exe -m cinema_os.cli --help` instead.

## Analyze a video

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --output "reports\scene-analysis.json"
```

Useful options:

```powershell
cinema-os analyze "scene.mp4" --sample-rate 2 --scene-threshold 0.55 --min-shot-seconds 1
cinema-os extract-frames "scene.mp4" --interval 2 --output-dir "frames"
cinema-os inspect "scene.mp4" --hash
```

The `analyze` command reports:

| Report section | Current method | Important limitation |
| --- | --- | --- |
| Shot detection | HSV histogram distance | Detects likely visual cuts, not semantic scenes |
| Motion | Sparse Lucas–Kanade optical flow | Cannot separate camera from subject motion reliably |
| Composition | Canny edge density across a 3×3 grid | Does not detect subjects or score artistic composition |
| Lighting | Grayscale luminance statistics | Does not infer color temperature, sensor exposure, or lighting direction |

## Project direction

The long-term product direction has two complementary modes:

- **Director Mode:** Human-led creative workflows with inspectable AI assistance and approval checkpoints.
- **Autonomous Filmmaking Mode:** A research goal for bounded, reviewable agent workflows under human oversight.

The roadmap is to establish reliable media understanding first, then build sequence-aware cinematic reasoning, director workflows, and carefully evaluated agent orchestration.

## Data and rights

Research data may include appropriately licensed existing footage and original footage captured or contributed with the necessary rights. Do not commit copyrighted films, client footage, private media, personal data, credentials, or large media assets without explicit authorization. Record provenance, license, consent status, and intended use for all datasets.

## Documentation

- [Project vision](docs/vision.md)
- [Proposed architecture](docs/architecture.md)
- [Cinematic Vision Engine v0.2](docs/vision-engine.md)
- [Roadmap](docs/roadmap.md)
- [Dataset policy](datasets/README.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).

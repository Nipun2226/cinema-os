# CINEMA OS

**An AI-native filmmaking operating system.**

CINEMA OS is an early-stage research and development project exploring how AI can understand, assist with, and eventually orchestrate the filmmaking process.

The goal is not simply to generate video clips. CINEMA OS aims to model the language and workflows of cinema: visual storytelling, cinematography, camera movement, lighting, composition, continuity, editing, and creative intent.

> **Project status:** Early development / experimental. The architecture and roadmap are proposals under active development. The first runnable utility is a local media metadata inspector; AI-based cinematic understanding is not implemented yet.

## Vision

Build a filmmaker-centric system that connects cinematic understanding with practical creative workflows. The long-term product direction includes:

- **Director Mode:** Human-directed workflows with AI assistance while the filmmaker retains creative authority.
- **Autonomous Filmmaking Mode:** An experimental goal in which coordinated agents can plan and execute defined filmmaking tasks under human oversight.
- **Cinematic Intelligence:** Analyze footage and references for composition, camera language, lighting, movement, continuity, and visual storytelling.
- **Multimodal Workflows:** Reason across scripts, text briefs, images, video, and production metadata.
- **Local-first Development:** Prioritize workflows that can run on filmmaker-owned hardware where feasible, with optional integrations to external models and services.

## Quick start

Python 3.10 or newer is required.

```bash
# Clone the repository
git clone https://github.com/Nipun2226/cinema-os.git
cd cinema-os

# Create and activate a virtual environment
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

# Install the package and development dependencies
python -m pip install -e ".[dev]"

# Run the test suite
python -m pytest

# Inspect a local media file
cinema-os inspect "/path/to/your/clip.mp4"
```

The CLI reports basic file metadata. Install FFmpeg (which provides `ffprobe`) to include container and stream details. Add `--hash` to calculate a SHA-256 digest; this reads the entire file.

Example:

```bash
cinema-os inspect ./sample.mp4 --hash
```

## What gap are we exploring?

Many generative video tools focus on producing individual outputs. Filmmaking, however, is a connected decision-making process. A useful filmmaking system needs to reason about why a shot exists, how it relates to neighboring shots, what visual language it uses, and whether it serves the director's intent.

CINEMA OS explores the gap between isolated media generation and a coherent, filmmaker-oriented workflow.

## Proposed system areas

These are design areas, not claims of completed functionality:

| Area | Intended responsibility |
| --- | --- |
| Director interface | Capture briefs, scripts, references, constraints, and approvals |
| Cinematic intelligence | Extract and reason about visual and cinematographic characteristics |
| Vision pipeline | Process images and video into structured observations |
| Agent orchestration | Coordinate specialized, reviewable task agents |
| Dataset tooling | Organize, annotate, and evaluate cinematic reference material |
| Workflow engine | Connect planning, analysis, generation, review, and export |
| Local runtime | Manage models, hardware constraints, and local services |

## Data approach

The research direction includes two complementary sources:

1. **Existing cinematic material** — appropriately licensed, public-domain, or otherwise authorized reference material.
2. **Original footage** — footage captured or contributed by filmmakers with the necessary rights and permissions.

Dataset documentation should record provenance, rights, consent where applicable, annotation conventions, and intended use. Do not commit copyrighted films, client footage, personal data, credentials, or large media assets to this repository without explicit permission.

## Development principles

- **Filmmaker in control:** AI recommendations should be inspectable and overridable.
- **Transparency:** Distinguish observed facts, model inferences, and creative suggestions.
- **Continuity matters:** Evaluate sequences and relationships between shots, not only isolated frames.
- **Modularity:** Keep model providers and pipelines replaceable.
- **Local-first where practical:** Respect hardware, privacy, and cost constraints.
- **Evaluation before claims:** Measure quality and reliability before describing a capability as production-ready.
- **Rights-aware data:** Track source, license, consent, and usage restrictions.

## Repository layout

```text
cinema-os/
├── .github/workflows/tests.yml
├── docs/
│   ├── vision.md
│   ├── architecture.md
│   └── roadmap.md
├── datasets/
│   └── README.md
├── models/
│   └── README.md
├── scripts/
│   └── README.md
├── src/cinema_os/
│   ├── __init__.py
│   ├── cli.py
│   └── inspect.py
├── tests/
│   └── test_inspect.py
├── .gitignore
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── README.md
└── SECURITY.md
```

## Current status

The project is in its foundation phase. A small command-line media inspector provides the first runnable vertical slice. The next milestones are a structured media representation, frame extraction, a rights-cleared evaluation set, and measured experiments in cinematic understanding.

See:
- [Project vision](docs/vision.md)
- [Architecture proposal](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Dataset policy and organization](datasets/README.md)

## Contributing

Early feedback, technical discussion, and carefully scoped contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

**CINEMA OS — empowering filmmakers with cinematic intelligence.**

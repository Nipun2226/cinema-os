# CINEMA OS

**An AI-native filmmaking operating system.**

CINEMA OS is an early-stage research and development project exploring how AI can understand, assist with, and eventually orchestrate the filmmaking process.

The goal is not simply to generate video clips. CINEMA OS aims to model the language and workflows of cinema: visual storytelling, cinematography, camera movement, lighting, composition, continuity, editing, and creative intent.

> **Project status:** Early development / experimental. The architecture and roadmap are proposals under active development. Features described here should not be interpreted as implemented unless explicitly marked otherwise.

## Vision

Build a filmmaker-centric system that connects cinematic understanding with practical creative workflows. The long-term product direction includes:

- **Director Mode:** Human-directed workflows with AI assistance while the filmmaker retains creative authority.
- **Autonomous Filmmaking Mode:** An experimental goal in which coordinated agents can plan and execute defined filmmaking tasks under human oversight.
- **Cinematic Intelligence:** Analyze footage and references for composition, camera language, lighting, movement, continuity, and visual storytelling.
- **Multimodal Workflows:** Reason across scripts, text briefs, images, video, and production metadata.
- **Local-first Development:** Prioritize workflows that can run on filmmaker-owned hardware where feasible, with optional integrations to external models and services.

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
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── .gitignore
├── docs/
│   ├── vision.md
│   ├── architecture.md
│   └── roadmap.md
├── cinema/
│   ├── director/
│   ├── intelligence/
│   ├── vision/
│   └── agents/
├── datasets/
│   └── README.md
├── models/
│   └── README.md
├── scripts/
│   └── README.md
└── tests/
    └── README.md
```

The directories are initial organization points. Implementation will be added incrementally.

## Current status

At this stage, CINEMA OS is in the foundation and architecture phase. The immediate work is to define interfaces, choose an initial vertical slice, establish reproducible local development, and build measurable evaluation examples.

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

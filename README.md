# PPE Compliance Detection

> **Multi-label PPE detection on synthetic worker images** (helmet / vest / gloves) with HOG + colour features and a sklearn fallback. Production reference: YOLOv8 + edge deploy + RTSP stream.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c8102e)

## Why this project
- Site safety is one of the highest-leverage CV use cases in industrial Dubai (construction, oil-and-gas, ports). PPE compliance — helmet, vest, gloves — is a clean multi-label problem with a clear ROI: every flagged non-compliance is a near-miss avoided.
- This repo ships a **>= 5,000-image synthetic worker generator** (PIL silhouettes with coloured PPE markers and configurable compliance) plus a HOG + colour-histogram + sklearn LR fallback so the full pipeline runs on CPU.
- Production reference (YOLOv8 detector, edge deploy with RTSP-fed inference, alert webhook) is documented in `docs/03_methodology.md`.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — YOLOv8 + edge deploy (HOG + colour LR fallback)](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/ppe_compliance/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target — synthetic data)

| Metric | Baseline (colour-only) | Notebook (HOG + colour + LR) | Production target (YOLOv8) |
|---|---|---|---|
| Macro per-PPE F1 | 0.62 | **0.84** | 0.93 |
| Helmet F1 | 0.71 | **0.88** | 0.96 |
| Vest F1 | 0.66 | **0.86** | 0.95 |
| Gloves F1 | 0.49 | **0.78** | 0.88 |
| p95 latency CPU | 12 ms | **35 ms** | 80 ms (edge GPU) |

## Quickstart

```bash
pip install -e ".[dev]"
python -m ppe_compliance.data            # generate >= 5,000 synthetic worker PNGs + manifest
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · scikit-image · Pillow · matplotlib · seaborn · joblib · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR

# Feasibility Study — PPE Compliance Detection

## 1. Data feasibility

### Primary: synthetic worker generator (this repo)
- **Source:** `src/ppe_compliance/data.py::make_dataset` produces >= 5,000 96x96 RGB worker silhouettes with optional coloured PPE markers (helmet=yellow, vest=orange, gloves=cyan), per-image lighting jitter, and 6 location codes.
- **Labels:** 3 binary PPE labels (`has_helmet`, `has_vest`, `has_gloves`).
- **License:** MIT (this repo).

### Reference (NOT used directly)
- **CHV (Construction Helmet/Vest)**, **PPE-K** style datasets — referenced as production-model benchmarks but not redistributed.

## 2. Technical feasibility
- **Notebook:** HOG + per-region colour-histogram features + sklearn LR per PPE label.
- **Production:** YOLOv8-n / YOLOv8-s detector with PPE class heads; ONNX export for Jetson; RTSP frame loop + per-frame inference; webhook for alerts.
- **Compute (notebook):** CPU, < 5 minutes for 5,000 samples.
- **Compute (production):** edge GPU/NPU device per camera, ~30 FPS at 640x640.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x Jetson-class edge device | amortised ~$15 |
| Cloud (alerts only) | ~$2 |
| Storage (snapshots) | ~$3 |
| **Total per camera** | **~$20 / mo** |

Value: a single avoided lost-time injury covers the system many times over.

## 4. Operational feasibility
- **Retraining:** quarterly with new synthetic + (post-pilot) real labelled batches.
- **Monitoring:** false-alert rate per camera per hour; per-PPE F1 on weekly holdout.
- **Human-in-the-loop:** alerts include snapshot for supervisor confirmation before escalation.

## 5. Ethical / legal feasibility
- **Privacy.** Edge inference; raw video does not leave the device. Only metadata + an obscured snapshot in alerts.
- **Worker consent.** Project assumes signage + workforce briefing as policy preconditions.

## 6. Recommendation
**Go.** Clear safety value, off-the-shelf production stack (YOLOv8 + Jetson), and a CPU-only notebook fallback that demonstrates the multi-label classification logic end-to-end.

# Business Requirements — PPE Compliance Detection

## 1. Problem Statement
Industrial sites (construction, oil-and-gas, ports, manufacturing) require workers to wear PPE — at minimum hard hat, high-visibility vest, and gloves — in operational zones. Periodic supervisor checks miss the majority of incidents. The target system continuously checks frames from site cameras (RTSP) for per-worker PPE compliance and routes near-miss alerts to the safety lead.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Safety lead | Reduce near-misses | -50% non-PPE near-misses per quarter |
| Site supervisor | Real-time alerting | Per-zone alert within 10 s of detection |
| HSE auditor | Evidence trail | Image snapshot + zone + timestamp logged |
| IT lead | Edge deploy | Single Jetson-class device per camera; no cloud video transfer |

## 3. Engineering Objectives
1. Generate **>= 5,000 synthetic worker images** with controlled PPE labels.
2. Achieve **macro per-PPE F1 >= 0.84** with the notebook fallback.
3. Document the YOLOv8 + edge-deploy + RTSP path with target F1 >= 0.93.
4. Serve `POST /check` returning `ppe_status` + `alerts` + `location_id` with **p95 < 100 ms**.
5. UI shows compliance badges + alert log per location.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Macro per-PPE F1 | mean over (helmet, vest, gloves) | >= 0.84 | 0.62 |
| False-alert rate | wrong alerts per camera per hour | <= 1.0/h | 4.5/h |
| Zone-level recall | % of true non-compliance flagged | >= 90% | 65% |
| Alert latency (p95) | image -> alert delivered | < 10 s | 60 s manual |

## 5. Scope
**In scope:** synthetic worker silhouettes; 3 binary PPE labels; HOG + colour + sklearn LR fallback; FastAPI inference; Next.js review UI with alert log table.
**Out of scope:** real surveillance footage, person re-identification, pose estimation, fall detection.

## 6. Constraints & Assumptions
- All synthetic images are obviously synthetic (silhouettes + flat colours).
- Notebook flow is CPU-only (Dataiku-compatible).
- Production deploy assumed Jetson-class edge with Ultralytics YOLOv8.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Colour-only false positives (neon shirt = vest) | High | Medium | HOG features + multi-label LR with negative-mining |
| Privacy concerns with site cameras | High | High | Edge inference; only metadata + bounded snapshot leaves device |
| Lighting drift (dawn/dusk) | Medium | Medium | Augmentation + per-camera calibration |

## 8. Timeline
- Week 1 — Synthetic generator + EDA
- Week 2 — HOG + colour features + LR per label
- Week 3 — API + UI + alert log
- Week 4 — Model card + content

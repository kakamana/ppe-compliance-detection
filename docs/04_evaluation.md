# Evaluation Plan — PPE Compliance Detection

## 1. Held-out test set
20% stratified split on the joint label tuple (helmet, vest, gloves), preserving prevalence.

## 2. Primary scorecard
| PPE | Precision | Recall | F1 |
|-----|-----------|--------|----|
| helmet | – | – | – |
| vest | – | – | – |
| gloves | – | – | – |
| **macro** | – | – | – |

## 3. Slice analysis
- by `location_id` (6 sites)
- by lighting jitter bucket (low / mid / high)
- by # PPE missing (0 / 1 / 2 / 3)

## 4. Calibration
- Reliability diagram per PPE label.
- ECE per label; mean ECE across the 3 labels.

## 5. Robustness
- Brightness shift +/- 30% -> measure macro F1.
- Add Gaussian noise (sigma in {5, 10, 20}) -> measure macro F1.
- Background swap (uniform grey -> random texture) -> measure macro F1 decay.

## 6. Operational metrics (synthetic stand-in)
- Simulated false-alert rate per camera per hour at the chosen threshold.
- Zone-level recall on the synthetic alert simulator.

## 7. Deployment readiness checklist
- [ ] Macro per-PPE F1 >= 0.84 on synthetic holdout
- [ ] Per-label calibration ECE <= 0.10
- [ ] /check returns ppe_status + alerts + location_id
- [ ] UI shows badges + alert log

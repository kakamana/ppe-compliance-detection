# Data Sources — #33 PPE Compliance Detection

## Primary
| # | Source | Type | License |
|---|--------|------|---------|
| 1 | `src/ppe_compliance/data.py::make_dataset` | Synthetic generator | MIT |

## Reference (NOT redistributed)
| Dataset | URL | Use |
|---------|-----|-----|
| CHV (Construction Helmet/Vest) | https://github.com/wujixiu/helmet-detection | Production-model reference |
| Pictor-PPE | https://github.com/ciber-lab/pictor-ppe | Production-model reference |

## Reproducing
```bash
python -m ppe_compliance.data --n 5000 --seed 42
```

Output:
- `data/processed/manifest.csv`
- `data/processed/images/<worker_id>.png`

## Attribution
None required for synthetic data.

# Data Card — #33 PPE Compliance Detection (synthetic)

## Dataset composition

| Layer | Source | Count | Purpose |
|-------|--------|-------|---------|
| Synthetic images | `src/ppe_compliance/data.py::make_dataset` | >= 5,000 96x96 RGB PNGs | Procedurally generated worker silhouettes |
| Manifest CSV | same module | one row per image | Multi-label PPE + location |

## Labels
- `has_helmet` (yellow head ellipse rendered)
- `has_vest` (orange torso block rendered)
- `has_gloves` (cyan glove rectangles rendered)

## Manifest schema
```
worker_id, image_path, location_id, has_helmet, has_vest, has_gloves
```

## Image storage
`data/processed/images/<worker_id>.png`

## Locations
6 codes: `SITE-A1, SITE-A2, SITE-B1, SITE-B2, SITE-C1, SITE-C2`. Uniformly assigned.

## Known biases
- Synthetic silhouettes do not capture real lighting, occlusion, pose variation, multi-worker scenes.
- Compliance prevalence is by-construction: helmet 0.65 / vest 0.60 / gloves 0.45.

## PII
**None.** Worker IDs are synthetic strings.

## Splits
Train 70% / val 15% / test 15%, stratified on the joint label tuple.

## Reproducing
```bash
python -m ppe_compliance.data --n 5000 --seed 42
```

## Licensing
MIT (this repo).

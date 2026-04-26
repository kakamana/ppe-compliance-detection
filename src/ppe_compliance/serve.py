"""Inference + alert formatting for PPE compliance."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

import numpy as np

from . import PPE_LABELS, models
from .features import featurize_image

THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load_clf():
    return models.load("ppe_lr.pkl")


def check_image(img_array: np.ndarray, location_id: str = "SITE-A1") -> dict:
    """Score a single image and emit PPE status + alerts.

    Returns:
        {
          "ppe_status": {"helmet": bool, "vest": bool, "gloves": bool},
          "probs": {"helmet": float, ...},
          "alerts": [{"missing": [...], "location_id": str, "timestamp": str}],
          "location_id": str,
        }
    """
    feats = featurize_image(img_array).reshape(1, -1)
    clf = _load_clf()
    probs = clf.predict_proba(feats)[0]
    flags = (probs >= THRESHOLD).astype(int)

    short = ("helmet", "vest", "gloves")
    status = {short[i]: bool(flags[i]) for i in range(len(PPE_LABELS))}
    prob_map = {short[i]: float(probs[i]) for i in range(len(PPE_LABELS))}

    missing = [k for k, v in status.items() if not v]
    alerts = []
    if missing:
        alerts.append({
            "missing": missing,
            "location_id": location_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    return {
        "ppe_status": status,
        "probs": prob_map,
        "alerts": alerts,
        "location_id": location_id,
    }

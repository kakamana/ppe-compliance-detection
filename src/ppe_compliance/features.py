"""HOG + colour-histogram + ROI-colour features for PPE compliance."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog

HOG_KW = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
    transform_sqrt=True,
)

# ROI windows (top, torso, arms) — fixed for the 96x96 generator output.
ROI_TOP = (38, 6, 58, 26)        # x0,y0,x1,y1 head area
ROI_TORSO = (34, 28, 62, 60)     # torso block
ROI_LEFT_GLOVE = (26, 50, 38, 60)
ROI_RIGHT_GLOVE = (58, 50, 70, 60)


def _color_hist(channel: np.ndarray, bins: int = 16) -> np.ndarray:
    h, _ = np.histogram(channel, bins=bins, range=(0, 255), density=False)
    h = h.astype(np.float32)
    return h / max(h.sum(), 1.0)


def _roi_mean_color(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = arr[y0:y1, x0:x1, :]
    if crop.size == 0:
        return np.zeros(3, dtype=np.float32)
    return crop.reshape(-1, 3).mean(axis=0).astype(np.float32) / 255.0


def featurize_image(arr: np.ndarray) -> np.ndarray:
    """Featurise one (H, W, 3) RGB image to a 1-D float32 vector."""
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    gray = arr.mean(axis=-1).astype(np.float32) / 255.0
    hog_v = hog(gray, **HOG_KW).astype(np.float32)

    cr = _color_hist(arr[..., 0])
    cg = _color_hist(arr[..., 1])
    cb = _color_hist(arr[..., 2])

    roi_top = _roi_mean_color(arr, ROI_TOP)
    roi_torso = _roi_mean_color(arr, ROI_TORSO)
    roi_lg = _roi_mean_color(arr, ROI_LEFT_GLOVE)
    roi_rg = _roi_mean_color(arr, ROI_RIGHT_GLOVE)

    return np.concatenate([hog_v, cr, cg, cb, roi_top, roi_torso, roi_lg, roi_rg]).astype(np.float32)


def load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def featurize_manifest(manifest: pd.DataFrame, root: Path) -> np.ndarray:
    rows = []
    for _, r in manifest.iterrows():
        rows.append(featurize_image(load_image(root / r["image_path"])))
    return np.vstack(rows)

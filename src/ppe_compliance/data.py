"""Synthetic worker silhouette generator for PPE compliance.

Generates >= 5,000 96x96 RGB PNGs and a manifest CSV with multi-label PPE
ground truth and location_id.

Usage:
    python -m ppe_compliance.data
    python -m ppe_compliance.data --n 6000 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import LOCATIONS, PPE_LABELS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"
IMG_DIR = PROCESSED / "images"

IMG_SIZE = 96

PPE_PRIOR = {
    "has_helmet": 0.65,
    "has_vest": 0.60,
    "has_gloves": 0.45,
}

# PPE colours (RGB).
COLOR_HELMET = (240, 210, 30)
COLOR_VEST = (255, 130, 30)
COLOR_VEST_STRIPE = (245, 245, 245)
COLOR_GLOVE = (40, 200, 220)


def _make_background(rng: np.random.Generator) -> Image.Image:
    arr = np.full((IMG_SIZE, IMG_SIZE, 3), 200, dtype=np.uint8)
    grad = np.linspace(180, 220, IMG_SIZE).reshape(1, -1)
    arr[..., 0] = grad
    arr[..., 1] = grad
    arr[..., 2] = (grad - 10).clip(0, 255)
    arr = arr + rng.normal(0, 6, arr.shape).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _draw_worker(img: Image.Image, rng: np.random.Generator) -> dict:
    """Draw a worker silhouette + return ROI coordinates for PPE drawing."""
    draw = ImageDraw.Draw(img)
    body_color = (
        int(rng.integers(80, 160)),
        int(rng.integers(80, 160)),
        int(rng.integers(80, 160)),
    )
    cx = IMG_SIZE // 2
    head_r = 10
    head_top = 6
    head_bbox = (cx - head_r, head_top, cx + head_r, head_top + 2 * head_r)
    draw.ellipse(head_bbox, fill=body_color)

    torso_top = head_top + 2 * head_r + 1
    torso_bottom = torso_top + 32
    torso_bbox = (cx - 14, torso_top, cx + 14, torso_bottom)
    draw.rectangle(torso_bbox, fill=body_color)

    # Arms
    arm_y0 = torso_top + 4
    arm_y1 = torso_top + 28
    left_arm = (cx - 22, arm_y0, cx - 14, arm_y1)
    right_arm = (cx + 14, arm_y0, cx + 22, arm_y1)
    draw.rectangle(left_arm, fill=body_color)
    draw.rectangle(right_arm, fill=body_color)

    # Legs
    leg_top = torso_bottom + 1
    leg_bot = min(IMG_SIZE - 4, leg_top + 24)
    draw.rectangle((cx - 10, leg_top, cx - 1, leg_bot), fill=body_color)
    draw.rectangle((cx + 1, leg_top, cx + 10, leg_bot), fill=body_color)

    return {
        "head_bbox": head_bbox,
        "torso_bbox": torso_bbox,
        "left_arm": left_arm,
        "right_arm": right_arm,
    }


def _draw_helmet(img: Image.Image, rois: dict) -> None:
    x0, y0, x1, y1 = rois["head_bbox"]
    helmet_bbox = (x0 - 1, y0 - 1, x1 + 1, y0 + (y1 - y0) // 2 + 1)
    ImageDraw.Draw(img).ellipse(helmet_bbox, fill=COLOR_HELMET)


def _draw_vest(img: Image.Image, rois: dict) -> None:
    x0, y0, x1, y1 = rois["torso_bbox"]
    ImageDraw.Draw(img).rectangle((x0 + 1, y0 + 2, x1 - 1, y1 - 2), fill=COLOR_VEST)
    stripe_y = y0 + (y1 - y0) // 2 - 2
    ImageDraw.Draw(img).rectangle((x0 + 2, stripe_y, x1 - 2, stripe_y + 3), fill=COLOR_VEST_STRIPE)


def _draw_gloves(img: Image.Image, rois: dict) -> None:
    for side in ("left_arm", "right_arm"):
        x0, y0, x1, y1 = rois[side]
        ImageDraw.Draw(img).rectangle((x0, y1 - 5, x1, y1 + 1), fill=COLOR_GLOVE)


def _apply_lighting_jitter(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.int16)
    gain = float(rng.uniform(0.85, 1.15))
    bias = int(rng.integers(-15, 16))
    arr = np.clip(arr * gain + bias, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _sample_labels(rng: np.random.Generator) -> dict[str, int]:
    return {k: int(rng.random() < PPE_PRIOR[k]) for k in PPE_LABELS}


def _generate_one(worker_id: str, rng: np.random.Generator) -> dict:
    img = _make_background(rng)
    rois = _draw_worker(img, rng)
    labels = _sample_labels(rng)
    if labels["has_helmet"]:
        _draw_helmet(img, rois)
    if labels["has_vest"]:
        _draw_vest(img, rois)
    if labels["has_gloves"]:
        _draw_gloves(img, rois)
    img = _apply_lighting_jitter(img, rng)

    out_path = IMG_DIR / f"{worker_id}.png"
    img.save(out_path)
    rec = {
        "worker_id": worker_id,
        "image_path": str(out_path.relative_to(DATA_DIR)),
        "location_id": str(rng.choice(LOCATIONS)),
    }
    rec.update(labels)
    return rec


def make_dataset(n: int = 5_000, seed: int = 42) -> pd.DataFrame:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = [_generate_one(f"W{i:06d}", rng) for i in range(n)]
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / "manifest.csv", index=False)
    return df


def _cli() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic PPE worker dataset")
    p.add_argument("--n", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    df = make_dataset(n=args.n, seed=args.seed)
    print(f"wrote {len(df):,} images -> {IMG_DIR}")
    print(df[list(PPE_LABELS)].mean().round(3).to_string())


if __name__ == "__main__":
    _cli()

"""Per-PPE LR fallback model."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import PPE_LABELS

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def build_classifier() -> Pipeline:
    base = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="liblinear")
    cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    return Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=False)),
        ("ovr", OneVsRestClassifier(cal)),
    ])


def train_classifier(X: np.ndarray, Y: np.ndarray) -> Pipeline:
    assert Y.shape[1] == len(PPE_LABELS), "Y must have one column per PPE label"
    clf = build_classifier()
    clf.fit(X, Y)
    return clf


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)

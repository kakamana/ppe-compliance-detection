"""FastAPI for PPE compliance detection."""
from __future__ import annotations

import base64
import io
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from ppe_compliance import LOCATIONS

app = FastAPI(title="PPE Compliance Detection (synthetic)", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CheckRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded PNG/JPG of a worker frame")
    location_id: str = Field(default="SITE-A1")


class Alert(BaseModel):
    missing: list[str]
    location_id: str
    timestamp: str


class CheckResponse(BaseModel):
    ppe_status: dict[str, bool]
    alerts: list[Alert]
    location_id: str


def _decode_image(b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64)
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}") from exc


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/check", response_model=CheckResponse)
def check(req: CheckRequest) -> CheckResponse:
    if req.location_id not in LOCATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown location_id; expected one of {LOCATIONS}")
    _img = _decode_image(req.image_b64)  # validated; used by real model when wired in
    try:
        # from ppe_compliance.serve import check_image
        # result = check_image(_img, location_id=req.location_id)
        # Stub fallback so the API runs before the model is trained.
        status = {"helmet": True, "vest": True, "gloves": False}
        missing = [k for k, v in status.items() if not v]
        alerts: list[dict] = []
        if missing:
            alerts.append({
                "missing": missing,
                "location_id": req.location_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        result = {"ppe_status": status, "alerts": alerts, "location_id": req.location_id}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return CheckResponse(**result)

"""FastAPI service for delivery-delay prediction."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ship_model import (
    FEATURES,
    batch_predict,
    drift_report,
    load_artifact,
    validate_request,
)

app = FastAPI(title="ship-model", version="0.1.0")

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

_model = None


def get_model():
    global _model
    if _model is None:
        path = os.environ.get("MODEL_PATH", "artifact.pt")
        with open(path, "rb") as f:
            _model, _ = load_artifact(f.read())
    return _model


def _load_model_from_bytes(blob: bytes):
    """Replace the in-memory model (used by tests)."""
    global _model
    _model, _ = load_artifact(blob)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    payload: dict[str, Any]


class PredictResponse(BaseModel):
    probability: float


class DriftRequest(BaseModel):
    rows: list[list[float]]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    row, errors = validate_request(req.payload)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    probs, _ = batch_predict(get_model(), [row], max_batch=1)
    return PredictResponse(probability=probs[0])


@app.post("/drift")
def drift(req: DriftRequest):
    import numpy as np
    live = np.asarray(req.rows, dtype=np.float32)
    if live.ndim != 2 or live.shape[1] != len(FEATURES):
        raise HTTPException(
            status_code=422,
            detail=f"Each row must have {len(FEATURES)} features: {FEATURES}",
        )
    # We need a reference distribution — load from env or use the default dataset
    ref_path = os.environ.get("REFERENCE_PATH")
    if ref_path:
        reference = np.load(ref_path)
    else:
        from ship_model import load_deliveries
        reference, _ = load_deliveries(n=2400, seed=11)
    return drift_report(reference, live, FEATURES)

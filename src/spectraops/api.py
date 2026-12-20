"""Serve inference via a small validated JSON REST API."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="SpectraOps", version="0.1.0")
FEATURES = 5


class PredictionRequest(BaseModel):
    samples: list[list[float]]


@lru_cache
def session() -> ort.InferenceSession:
    path = os.environ.get("MODEL_PATH", "models/model.onnx")
    if not Path(path).is_file():
        raise RuntimeError("ONNX model is missing")
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@app.get("/health")
def health() -> dict[str, str]:
    try:
        session()
    except (RuntimeError, OSError) as exc:
        raise HTTPException(503, "Model unavailable") from exc
    return {"status": "ok", "version": os.environ.get("APP_VERSION", "0.1.0")}


@app.post("/predict")
def predict(request: PredictionRequest, x_api_key: str | None = Header(None)):
    secret = os.environ.get("API_KEY")
    if secret and x_api_key != secret:
        raise HTTPException(401, "Invalid API key")
    if not 1 <= len(request.samples) <= int(os.environ.get("MAX_BATCH", "64")):
        raise HTTPException(422, "Invalid batch size")
    if any(len(row) != FEATURES for row in request.samples):
        raise HTTPException(422, "Each row must contain five absorbance values")
    x = np.asarray(request.samples, dtype=np.float32)
    if not np.isfinite(x).all():
        raise HTTPException(422, "Inputs must be finite")
    values = session().run(None, {"absorbance": x})[0]
    return {"predictions": values[:, 0].tolist()}

"""
Real-Time Anomaly Detection API — FastAPI + WebSocket streaming.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from detection.engine import AnomalyDetectionEngine, DetectorConfig, AnomalyMethod

log = logging.getLogger(__name__)

app = FastAPI(
    title="Anomaly Detection API",
    version="2.0.0",
    description="Real-time multi-modal anomaly detection service",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

_engine: Optional[AnomalyDetectionEngine] = None


def get_engine() -> AnomalyDetectionEngine:
    global _engine
    if _engine is None:
        cfg  = DetectorConfig(method=AnomalyMethod.ENSEMBLE)
        path = os.getenv("MODEL_PATH", "artifacts/detector")
        try:
            _engine = AnomalyDetectionEngine.load(path)
            log.info("Loaded detector from %s", path)
        except Exception:
            _engine = AnomalyDetectionEngine(cfg)
            log.warning("No saved detector — using fresh engine")
    return _engine


# ── Schemas ───────────────────────────────────────────────────────────────

class FitRequest(BaseModel):
    data:          List[List[float]]
    feature_names: Optional[List[str]] = None

class DetectRequest(BaseModel):
    data:            List[List[float]]
    feature_names:   Optional[List[str]] = None
    return_scores:   bool = True

class DetectResponse(BaseModel):
    n_anomalies:  int
    anomaly_rate: float
    labels:       List[int]
    scores:       Optional[List[float]] = None
    latency_ms:   float
    top_features: Optional[List[dict]] = None


# ── REST Endpoints ─────────────────────────────────────────────────────────

@app.post("/fit", summary="Fit detector on reference data")
async def fit(req: FitRequest):
    X = np.array(req.data, dtype=np.float32)
    get_engine().fit(X)
    path = os.getenv("MODEL_PATH", "artifacts/detector")
    get_engine().save(path)
    return {"status": "fitted", "samples": len(X), "features": X.shape[1]}


@app.post("/detect", response_model=DetectResponse, summary="Detect anomalies")
async def detect(req: DetectRequest):
    engine = get_engine()
    if not engine._fitted:
        raise HTTPException(400, "Engine not fitted — POST /fit first")
    X      = np.array(req.data, dtype=np.float32)
    result = engine.detect(X, feature_names=req.feature_names)
    return DetectResponse(
        n_anomalies=result.n_anomalies,
        anomaly_rate=result.anomaly_rate,
        labels=result.labels.tolist(),
        scores=result.scores.tolist() if req.return_scores else None,
        latency_ms=result.latency_ms,
        top_features=(
            result.top_features.to_dict("records")
            if result.top_features is not None else None
        ),
    )


@app.get("/health")
async def health():
    engine = get_engine()
    return {"status": "ok", "fitted": engine._fitted,
            "method": engine.cfg.method, "threshold": engine.cfg.anomaly_threshold}


# ── WebSocket Streaming ────────────────────────────────────────────────────

@app.websocket("/ws/stream")
async def stream_detection(ws: WebSocket):
    """
    Real-time streaming endpoint.
    Client sends: {"data": [[f1, f2, ...], ...]}
    Server sends: {"scores": [...], "anomalies": [...], "latency_ms": ...}
    """
    await ws.accept()
    engine = get_engine()
    log.info("WebSocket client connected")
    try:
        while True:
            raw = await ws.receive_text()
            payload = json.loads(raw)
            X = np.array(payload["data"], dtype=np.float32)
            if not engine._fitted:
                await ws.send_json({"error": "Engine not fitted"})
                continue
            result = engine.detect(X)
            await ws.send_json({
                "scores":     [round(float(s), 4) for s in result.scores],
                "anomalies":  result.labels.tolist(),
                "n_anomalies": result.n_anomalies,
                "latency_ms": result.latency_ms,
            })
    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")

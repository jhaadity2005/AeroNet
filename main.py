"""FastAPI backend serving the AeroNet ANN Air Quality Prediction System."""
from __future__ import annotations
import json
import os
from typing import Dict, Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ml.aqi_calculator import compute_cpcb_aqi, category_from_aqi, AQI_CATEGORIES
from ml.ann_model import DualHeadAQI_ANN, WEIGHTS_PATH, METRICS_PATH, train_and_evaluate

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(BASE_DIR, "index.html")

app = FastAPI(
    title="AeroNet ANN — Air Quality Prediction API",
    version="1.0.0",
    description="Live Dual-Head Artificial Neural Network (ANN) API for AQI forecasting and CPCB/WHO analysis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL: DualHeadAQI_ANN | None = None


def get_model() -> DualHeadAQI_ANN:
    global _MODEL
    if _MODEL is None:
        if not os.path.exists(WEIGHTS_PATH):
            train_and_evaluate(benchmark_rows=20000, epochs=10)
        _MODEL = DualHeadAQI_ANN.load(WEIGHTS_PATH)
    return _MODEL


class AirQualityInput(BaseModel):
    pm25: float = Field(..., ge=0.0, le=1000.0, description="PM2.5 in ug/m3")
    pm10: float = Field(..., ge=0.0, le=1200.0, description="PM10 in ug/m3")
    no2: float = Field(..., ge=0.0, le=800.0, description="NO2 in ug/m3")
    so2: float = Field(..., ge=0.0, le=2400.0, description="SO2 in ug/m3")
    co: float = Field(..., ge=0.0, le=50.0, description="CO in mg/m3")
    o3: float = Field(..., ge=0.0, le=1000.0, description="O3 in ug/m3")
    temp_c: float = Field(26.0, ge=-30.0, le=60.0, description="Temperature in Celsius")
    humidity_pct: float = Field(55.0, ge=0.0, le=100.0, description="Relative humidity (%)")
    wind_kmh: float = Field(8.0, ge=0.0, le=150.0, description="Wind speed (km/h)")
    hour: float = Field(14.0, ge=0.0, le=23.0, description="Hour of day (0-23)")


@app.get("/")
def serve_frontend():
    if os.path.exists(INDEX_HTML):
        return FileResponse(INDEX_HTML)
    return {"status": "ok", "message": "AeroNet ANN API is running. Visit /docs for Swagger UI."}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": os.path.exists(WEIGHTS_PATH),
        "metrics_available": os.path.exists(METRICS_PATH),
    }


@app.get("/api/metrics")
def metrics() -> Dict[str, Any]:
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="Metrics artifact not found. Run ml/ann_model.py first.")
    with open(METRICS_PATH) as f:
        return json.load(f)


@app.post("/api/predict")
def predict_aqi(payload: AirQualityInput) -> Dict[str, Any]:
    model = get_model()
    x = np.array([[
        payload.pm25, payload.pm10, payload.no2, payload.so2, payload.co, payload.o3,
        payload.temp_c, payload.humidity_pct, payload.wind_kmh, payload.hour
    ]], dtype=np.float32)

    aqi_pred_arr, probs_arr = model.predict(x)
    ann_aqi = round(float(aqi_pred_arr[0]), 1)
    probs = probs_arr[0]
    cat_idx = int(np.argmax(probs))
    ann_cat = AQI_CATEGORIES[cat_idx]
    cpcb = compute_cpcb_aqi(payload.dict())

    return {
        "ann_predicted_aqi": ann_aqi,
        "ann_category": ann_cat["name"],
        "ann_category_color": ann_cat["color"],
        "ann_advisory": ann_cat["advisory"],
        "ann_class_probabilities": [
            {"category": AQI_CATEGORIES[i]["name"], "probability_pct": round(float(probs[i]) * 100.0, 2)}
            for i in range(len(AQI_CATEGORIES))
        ],
        "cpcb_current": cpcb,
        "notice": "Educational and screening air-quality forecast only. Follow official CPCB/SAFAR advisories for health decisions.",
    }

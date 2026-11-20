from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features.windows import FEATURE_COLUMNS, FEATURE_VERSION

ROOT = Path(__file__).resolve().parents[1]
GROWTH_MODEL_DIR = ROOT / "reports" / "evaluation" / "growth" / "models"
LEGACY_MODEL_DIR = ROOT / "reports" / "evaluation" / "latest" / "models"
MODEL_DIR = GROWTH_MODEL_DIR if GROWTH_MODEL_DIR.exists() else LEGACY_MODEL_DIR
GROWTH_DIR = ROOT / "reports" / "evaluation" / "growth"
app = FastAPI(title="User Conversion Prediction API", version="0.1.0")


class UserFeatures(BaseModel):
    view_count: int = Field(ge=0, le=100000)
    search_count: int = Field(ge=0, le=100000)
    add_to_cart_count: int = Field(ge=0, le=100000)
    remove_from_cart_count: int = Field(ge=0, le=100000)
    purchase_count: int = Field(ge=0, le=100000)
    active_days: int = Field(ge=0, le=31)
    unique_items: int = Field(ge=0, le=100000)
    days_since_last_event: float = Field(ge=0, le=3650)
    recent_7d_views: int = Field(default=0, ge=0, le=100000)
    recent_7d_searches: int = Field(default=0, ge=0, le=100000)
    recent_7d_add_to_cart: int = Field(default=0, ge=0, le=100000)
    recent_7d_remove_from_cart: int = Field(default=0, ge=0, le=100000)
    recent_7d_purchases: int = Field(default=0, ge=0, le=100000)
    recent_7d_activity_ratio: float = Field(default=0, ge=0, le=1)
    cart_to_view_ratio: float = Field(default=0, ge=0)
    purchase_to_view_ratio: float = Field(default=0, ge=0)
    net_add_to_cart: int = 0


def model_path() -> Path:
    configured = os.getenv("CONVERSION_MODEL_PATH")
    model_dir = Path(configured) if configured else MODEL_DIR
    if configured and model_dir.suffix.lower() in {".joblib", ".pkl"}:
        return model_dir
    selected = model_dir / "selected_model.txt"
    name = selected.read_text(encoding="utf-8").strip() if selected.exists() else "logistic"
    return model_dir / f"{name}.joblib"


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    path = model_path()
    if not path.exists():
        raise FileNotFoundError(f"model artifact not found: {path}")
    return joblib.load(path)


@app.get("/health")
def health() -> dict:
    path = model_path()
    return {"status": "ok", "model_ready": path.exists(), "model_path": str(path)}


@app.post("/predict")
def predict(features: UserFeatures) -> dict:
    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    bundle_features = bundle.get("feature_columns")
    if bundle_features != FEATURE_COLUMNS:
        raise HTTPException(status_code=500, detail="model feature contract does not match API feature contract")
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise HTTPException(status_code=500, detail="model feature version does not match API feature version")
    values = features.model_dump() if hasattr(features, "model_dump") else features.dict()
    x = pd.DataFrame([[values[name] for name in bundle_features]], columns=bundle_features)
    probability = float(bundle["model"].predict_proba(x)[0, 1])
    return {"purchase_probability_7d": probability, "model": bundle.get("model_name", "unknown"), "interpretation": "response propensity, not causal uplift"}


@lru_cache(maxsize=1)
def load_growth_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    customers_path = GROWTH_DIR / "customers.parquet"
    recommendations_path = GROWTH_DIR / "recommendations.parquet"
    if not customers_path.exists() or not recommendations_path.exists():
        raise FileNotFoundError("growth reports are unavailable; run run_growth.py first")
    return pd.read_parquet(customers_path), pd.read_parquet(recommendations_path)


@app.get("/growth/users/{customer_id}")
def growth_user(customer_id: str) -> dict:
    try:
        customers, recommendations = load_growth_tables()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    match = customers.loc[customers["customer_id"].eq(customer_id.upper())]
    if match.empty:
        raise HTTPException(status_code=404, detail="customer not found")
    row = match.iloc[0]
    recs = recommendations.loc[recommendations["customer_id"].eq(customer_id.upper())].sort_values("rank")
    return {
        "customer_id": row["customer_id"],
        "segment": row["user_segment"],
        "purchase_probability_7d": float(row["purchase_probability_7d"]),
        "purchase_count_30d": int(row["rfm_frequency"]),
        "days_since_last_purchase": None if pd.isna(row["days_since_last_purchase"]) else float(row["days_since_last_purchase"]),
        "price_bucket_preference": None if pd.isna(row["price_bucket_preference"]) else float(row["price_bucket_preference"]),
        "recommendations": recs[["item_id", "rank", "category_id", "price_bucket", "reason"]].to_dict(orient="records"),
        "interpretation": "离线行为相关性结果，不代表因果增量。",
    }

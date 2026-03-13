# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 14:52:10 2025

@author: tsoukj

SKILLAB Occupational Demand Forecaster
-------------------------
FastAPI service for time-series demand forecasting on occupational datasets.

Implements multiple forecasting methods:
- SARIMAX
- Prophet
- Random Forest (recursive, direct)
- Hybrid Prophet + RF

Features:
- Training endpoint (/train) to fit models per (occupation, method)
- Forecast endpoint (/forecast) to generate forecasts from trained models
- Model registry inspection (/models)
- Health check (/health)

Datasets are expected in CSV format:
    total_ads_per_month_{occupation}.csv
with columns ["month", "total_jobs", "occupation_jobs"].
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import date
from contextlib import asynccontextmanager
from typing import Literal, Optional, List, Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
# Prophet is optional (heavy dependency)
try:
    from prophet import Prophet  # optional
    _HAS_PROPHET = True
except Exception:
    _HAS_PROPHET = False


# -------------------------------------------------------------------
# App & In-Memory Registry
# -------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Model registry: keeps trained artifacts in memory
# Key = (occupation, method), Value = dict with model + metadata
REGISTRY: Dict[tuple, dict] = {}

# Dataset location (default = ./datasets)
DATA_DIR = os.environ.get("OJA_DATA_DIR", "datasets")
FILENAME_TPL = "total_ads_per_month_{occupation}.csv"
AUTO_TRAIN_ON_STARTUP = os.environ.get("AUTO_TRAIN_ON_STARTUP", "true").strip().lower() in {"1", "true", "yes", "on"}
STARTUP_TRAIN_UNTIL = os.environ.get("STARTUP_TRAIN_UNTIL", "2024-12-31") or None
STARTUP_RF_DIRECT_HORIZON = int(os.environ.get("STARTUP_RF_DIRECT_HORIZON", "24"))
_DEFAULT_STARTUP_METHODS = "sarimax,rf_recursive,rf_direct,prophet,hybrid_prophet_rf" if _HAS_PROPHET else "sarimax,rf_recursive,rf_direct"
STARTUP_METHODS = [
    method.strip() for method in os.environ.get("STARTUP_METHODS", _DEFAULT_STARTUP_METHODS).split(",")
    if method.strip()
]


# -------------------------------------------------------------------
# Data Utilities
# -------------------------------------------------------------------
def load_df(occupation: str, train_until: Optional[str] = None) -> pd.DataFrame:
    """
    Load dataset for a given occupation.

    Args:
        occupation: Occupation identifier (used in filename pattern)
        train_until: Optional cutoff date (YYYY-MM-DD) for training

    Returns:
        pd.DataFrame with share_index and monthly DateTimeIndex
    """
    path = os.path.join(DATA_DIR, FILENAME_TPL.format(occupation=occupation))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, parse_dates=["month"])
    req_cols = {"month", "total_jobs", "occupation_jobs"}
    if not req_cols.issubset(df.columns):
        raise HTTPException(400, f"Dataset must contain columns {sorted(req_cols)}")

    # Filter valid rows and compute share_index
    df = df[(df["total_jobs"] > 0) & (df["occupation_jobs"].notna())].copy()
    df["share_index"] = df["occupation_jobs"] / df["total_jobs"]  # normalized target
    df["month"] = pd.to_datetime(df["month"])
    df = df.set_index("month").asfreq("MS")
    
    # Apply optional cutoff
    if train_until:
        df = df.loc[:pd.to_datetime(train_until)]
    return df.sort_index()


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add month, year, quarter features."""
    out = frame.copy()
    out["month_num"] = out.index.month
    out["year"] = out.index.year
    out["quarter"] = out.index.quarter
    return out


def add_lag_rolling_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lag and rolling statistics on share_index."""
    s = frame["share_index"]
    out = frame.copy()
    out["share_index_1m_ago"] = s.shift(1)
    out["share_index_2m_ago"] = s.shift(2)
    out["rolling_mean_3m"] = s.rolling(3).mean()
    out["rolling_std_3m"] = s.rolling(3).std(ddof=0)
    out["share_index_MoM"] = s.diff(1)
    out["share_index_YoY"] = s.diff(12)
    return out

# Features used by RF models
FEATURES = [
    "month_num", "year", "quarter",
    "share_index_1m_ago", "share_index_2m_ago",
    "rolling_mean_3m", "rolling_std_3m",
    "share_index_MoM", "share_index_YoY"
]


# -------------------------------------------------------------------
# Pydantic Schemas (Requests & Responses)
# -------------------------------------------------------------------
Method = Literal["sarimax", "prophet", "rf_recursive", "rf_direct", "hybrid_prophet_rf"]


def _parse_method(value: str) -> Method:
    allowed = {"sarimax", "prophet", "rf_recursive", "rf_direct", "hybrid_prophet_rf"}
    if value not in allowed:
        raise ValueError(f"Unsupported startup method '{value}'. Allowed values: {sorted(allowed)}")
    return value  # type: ignore[return-value]

class TrainResponse(BaseModel):
    occupation: str
    trained_methods: List[Method]
    train_last_date: date


class ForecastPoint(BaseModel):
    ds: date
    yhat: float
    yhat_lower: Optional[float] = None
    yhat_upper: Optional[float] = None
    yhat_corrected: Optional[float] = None  # for hybrid


class GroundTruthPoint(BaseModel):
    ds: date
    share_index: float


class ForecastResponse(BaseModel):
    occupation: str
    method: Method
    train_last_date: date
    forecast_start: date
    forecast_end: date
    ground_truth: List[GroundTruthPoint]
    forecast: List[ForecastPoint]
    

class TrainRequest(BaseModel):
    occupation: str = Field(..., description="Occupation label in the filename pattern")
    methods: List[Method] = Field(..., description="Which model families to train")
    train_until: Optional[str] = Field(None, description="Last date (YYYY-MM-DD) to use for training")


class ForecastRequest(BaseModel):
    occupation: str
    method: Method
    horizon: int = Field(..., gt=0, le=36, description="Months ahead (max 36 for safety)")
    start_after_last: bool = Field(True, description="Forecast begins month after last observation")
    # Optional: fixed start date for forecasting (ignored if start_after_last=True)
    start_date: Optional[str] = None


# -------------------------------------------------------------------
# Train models at startup
# -------------------------------------------------------------------
def available_occupations() -> List[str]:
    """Infer occupation names from dataset filenames in DATA_DIR."""
    if not os.path.isdir(DATA_DIR):
        return []

    occupations = []
    prefix = "total_ads_per_month_"
    suffix = ".csv"
    for filename in os.listdir(DATA_DIR):
        if filename.startswith(prefix) and filename.endswith(suffix):
            occupations.append(filename[len(prefix):-len(suffix)])
    return sorted(occupations)


def train_method(df: pd.DataFrame, method: Method, train_until: Optional[str]) -> dict:
    """Train a single forecasting method."""
    if method == "sarimax":
        return train_sarimax(df, train_until)
    if method == "prophet":
        return train_prophet(df, train_until)
    if method == "rf_recursive":
        return train_rf_recursive(df, train_until)
    if method == "rf_direct":
        return train_rf_direct(df, horizon=STARTUP_RF_DIRECT_HORIZON, train_until=train_until)
    if method == "hybrid_prophet_rf":
        return train_hybrid_prophet_rf(df, train_until)
    raise HTTPException(400, f"Unknown method {method}")


def train_registry_on_startup() -> None:
    """Preload models into the in-memory registry during application startup."""
    occupations = available_occupations()
    if not occupations:
        logger.warning("Startup training skipped: no datasets found in '%s'.", DATA_DIR)
        return

    methods = [_parse_method(method) for method in STARTUP_METHODS]
    if not _HAS_PROPHET:
        methods = [method for method in methods if method not in {"prophet", "hybrid_prophet_rf"}]

    for occupation in occupations:
        try:
            df = load_df(occupation, train_until=STARTUP_TRAIN_UNTIL)
        except Exception as exc:
            logger.exception("Startup training failed while loading '%s': %s", occupation, exc)
            continue

        if df.empty:
            logger.warning("Startup training skipped '%s': dataset is empty after filtering.", occupation)
            continue

        for method in methods:
            try:
                REGISTRY[(occupation, method)] = train_method(df, method, STARTUP_TRAIN_UNTIL)
                logger.info("Startup trained %s/%s", occupation, method)
            except Exception as exc:
                logger.exception("Startup training failed for %s/%s: %s", occupation, method, exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if AUTO_TRAIN_ON_STARTUP:
        train_registry_on_startup()
    yield

app = FastAPI(title="SKILLAB Demand Forecaster", version="0.1.0", lifespan=lifespan)


# -------------------------------------------------------------------
# Training Functions (per method)
# -------------------------------------------------------------------
def train_sarimax(df: pd.DataFrame, train_until: Optional[str] = None) -> dict:
    """Train SARIMAX on share_index series."""
    if train_until:
        cutoff = pd.to_datetime(train_until)
        df = df.loc[:cutoff].copy()
    y = df["share_index"].asfreq("MS")
    model = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,12))
    res = model.fit(disp=False)
    return {"model": res, "train_until": (train_until or df.index.max().date().isoformat())}


def train_prophet(df: pd.DataFrame, train_until: Optional[str] = None) -> dict:
    """Train Prophet model (if available)."""
    if not _HAS_PROPHET:
        raise HTTPException(501, "Prophet not available.")
    if train_until:
        cutoff = pd.to_datetime(train_until)
        df = df.loc[:cutoff].copy()
    pdf = df.reset_index()[["month", "share_index"]].rename(
        columns={"month": "ds", "share_index": "y"}
    )
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, seasonality_mode="additive")
    m.fit(pdf)
    return {"model": m, "train_until": (train_until or df.index.max().date().isoformat())}


def build_rf_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess dataframe with calendar, lag, and rolling features."""
    X = add_calendar_features(df)
    X = add_lag_rolling_features(X)
    return X.dropna().copy()


def train_rf_recursive(df: pd.DataFrame, train_until: Optional[str] = None) -> dict:
    """Train RF model recursively (uses its own predictions for lags)."""
    if train_until:
        cutoff = pd.to_datetime(train_until)
        df = df.loc[:cutoff].copy()
    X = build_rf_training_frame(df)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X[FEATURES], X["share_index"])
    return {"model": model, "last_frame": X, "train_until": train_until or df.index.max().date().isoformat()}


def train_rf_direct(df: pd.DataFrame, horizon: int, train_until: Optional[str] = None) -> dict:
    """Train RF models directly for each horizon t+1...t+h."""
    if train_until:
        cutoff = pd.to_datetime(train_until)
        df = df.loc[:cutoff].copy()
    X = build_rf_training_frame(df)
    direct = X.copy()
    for h in range(1, horizon + 1):
        direct[f"target_t+{h}"] = direct["share_index"].shift(-h)
    direct = direct.dropna().copy()

    models = {}
    X_train = direct[FEATURES]
    for h in range(1, horizon + 1):
        y_h = direct[f"target_t+{h}"]
        m = RandomForestRegressor(n_estimators=200, random_state=42)
        m.fit(X_train, y_h)
        models[h] = m

    # Save the *last* fully-populated feature row to derive future features (fixed lags)
    last_row = direct.iloc[-1][FEATURES]
    return {"models": models, "last_features": last_row.to_dict(), "trained_horizon": horizon, "train_until": train_until or df.index.max().date().isoformat()}


def train_hybrid_prophet_rf(df: pd.DataFrame, train_until: Optional[str] = None) -> dict:
    """Hybrid Prophet + RF residual correction model."""
    if train_until:
        cutoff = pd.to_datetime(train_until)
        df = df.loc[:cutoff].copy()

    # 1) Fit Prophet on all data
    pdf = df.reset_index()[["month", "share_index"]].rename(columns={"month": "ds", "share_index": "y"})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, seasonality_mode="additive")
    m.fit(pdf)
    forecast_in = m.predict(pdf[["ds"]])

    # 2) Residuals
    merged = pdf.copy()
    merged["prophet_yhat"] = forecast_in["yhat"].values
    merged["residual"] = merged["y"] - merged["prophet_yhat"]

    # 3) RF on residuals with simple time features & lags
    merged["month_num"] = merged["ds"].dt.month
    merged["year"] = merged["ds"].dt.year
    merged["lag_1"] = merged["y"].shift(1)
    merged["lag_2"] = merged["y"].shift(2)
    merged["rolling_mean_3"] = merged["y"].rolling(3).mean()
    merged["rolling_std_3"] = merged["y"].rolling(3).std(ddof=0)
    merged = merged.dropna().copy()

    feats = ["month_num", "year", "lag_1", "lag_2", "rolling_mean_3", "rolling_std_3", "prophet_yhat"]
    X_rf, y_rf = merged[feats], merged["residual"]
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_rf, y_rf)

    return {"prophet": m, "rf": rf, "rf_features": feats, "train_until": train_until or df.index.max().date().isoformat()}


# -------------------------------------------------------------------
# Forecast Functions (per method)
# -------------------------------------------------------------------
def forecast_sarimax(art: dict, horizon: int, start_idx: pd.Timestamp) -> pd.DataFrame:
    """
    Generate forecasts using a fitted SARIMAX model.

    Args:
        art: Trained SARIMAX artifact (contains model + metadata)
        horizon: Number of months ahead to forecast
        start_idx: First forecast date (monthly start)

    Returns:
        pd.DataFrame with yhat and optional confidence intervals
    """
    res = art["model"]
    fut = res.get_forecast(steps=horizon)
    idx = pd.date_range(start=start_idx, periods=horizon, freq="MS")
    mean = pd.Series(fut.predicted_mean.values, index=idx)
    ci = fut.conf_int(alpha=0.2) if hasattr(fut, "conf_int") else None

    out = pd.DataFrame({"yhat": mean})
    if ci is not None and ci.shape[0] == horizon:
        out["yhat_lower"] = ci.iloc[:, 0].values
        out["yhat_upper"] = ci.iloc[:, 1].values
    return out


def forecast_prophet(art: dict, horizon: int, start_idx: pd.Timestamp) -> pd.DataFrame:
    """
    Generate forecasts using a fitted Prophet model.

    Args:
        art: Trained Prophet artifact
        horizon: Number of months ahead to forecast
        start_idx: First forecast date (monthly start)

    Returns:
        Prophet forecast with ds, yhat, yhat_lower, yhat_upper
    """
    m = art["model"]
    # Make a future df that extends by 'horizon' months beyond the last observed date
    needed = (pd.period_range(start=start_idx, periods=horizon, freq="M").size)
    future = m.make_future_dataframe(periods=needed, freq="MS", include_history=True)
    fc = m.predict(future)

    # Keep only rows strictly after the last observation (start_idx..)
    fc = fc[fc["ds"] >= start_idx].copy().iloc[:horizon]
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].set_index("ds")


def forecast_rf_recursive(art: dict, horizon: int, start_idx: pd.Timestamp) -> pd.DataFrame:
    """
    Generate forecasts using recursive RF.
    - Predict one step ahead
    - Feed prediction back as lag for the next step

    Args:
        art: Trained RF artifact with model + last_frame
        horizon: Months ahead
        start_idx: First forecast date

    Returns:
        pd.DataFrame with yhat values for each forecast month
    """
    model = art["model"]
    last_frame = art["last_frame"].copy()
    last_row = last_frame.iloc[-1].copy()

    preds = []
    idx = []

    # Maintain a simple lag buffer (use observed last_frame history)
    lag_buffer = [
        last_row["share_index_2m_ago"],
        last_row["share_index_1m_ago"],
        last_row["share_index"],
    ]
    
    # Expand to 12 if available by peeking back into frame
    hist_vals = last_frame["share_index"].values
    for _ in range(9):   # make 12 total if possible
        lag_buffer.insert(0, hist_vals[-3 - _] if len(hist_vals) >= 3+_ else lag_buffer[0])

    # Recursive forecasting loop
    for h in range(1, horizon + 1):
        next_month = (start_idx + pd.DateOffset(months=h-1))
        # build new feature row
        feat = {
            "month_num": next_month.month,
            "year": next_month.year,
            "quarter": (next_month.month - 1)//3 + 1,
            "share_index_1m_ago": lag_buffer[-1],
            "share_index_2m_ago": lag_buffer[-2],
            "rolling_mean_3m": np.mean(lag_buffer[-3:]),
            "rolling_std_3m": np.std(lag_buffer[-3:], ddof=0),
            "share_index_MoM": lag_buffer[-1] - lag_buffer[-2],
            "share_index_YoY": np.nan
        }
        X_pred = pd.DataFrame([feat])[FEATURES].fillna(0)
        yhat = model.predict(X_pred)[0]

        preds.append(yhat)
        idx.append(next_month)

        # update lag buffer
        lag_buffer.append(yhat)
        if len(lag_buffer) > 12:
            lag_buffer.pop(0)

    return pd.DataFrame({"yhat": preds}, index=pd.DatetimeIndex(idx, freq="MS"))


def forecast_rf_direct(art: dict, horizon: int, start_idx: pd.Timestamp) -> pd.DataFrame:
    """
    Generate forecasts using direct RF.
    - Train one model per horizon (t+1, t+2, ..., t+h)
    - Forecasts are independent, no recursion

    Args:
        art: Trained RF artifact (contains per-horizon models)
        horizon: Number of months ahead to forecast
        start_idx: First forecast date

    Returns:
        pd.DataFrame with yhat values
    """
    models = art["models"]
    base_feats = art["last_features"].copy()
    preds = []
    idx = []

    # Ensure requested horizon ≤ trained horizon
    H = min(horizon, art.get("trained_horizon", horizon))
    if horizon > H:
        raise HTTPException(400, f"rf_direct trained for {H} months; requested {horizon}. Retrain with larger horizon.")

    # Predict independently for each horizon h
    for h in range(1, H + 1):
        forecast_month = (start_idx + pd.DateOffset(months=h-1))
        feat = base_feats.copy()
        # overwrite calendar bits for that specific forecast month
        feat["month_num"] = forecast_month.month
        feat["year"] = forecast_month.year
        feat["quarter"] = (forecast_month.month - 1)//3 + 1

        X_pred = pd.DataFrame([feat])[FEATURES].fillna(0)
        model_h = models.get(h)
        if model_h is None:
            # if someone asked for horizon > trained horizons
            model_h = models[max(models.keys())]
        yhat = model_h.predict(X_pred)[0]
        preds.append(yhat)
        idx.append(forecast_month)

    return pd.DataFrame({"yhat": preds}, index=pd.DatetimeIndex(idx, freq="MS"))


def forecast_hybrid_prophet_rf(art: dict, horizon: int, start_idx: pd.Timestamp) -> pd.DataFrame:
    """
    Generate forecasts using Hybrid Prophet + RF.
    - Prophet provides baseline forecast
    - RF corrects Prophet residuals using lag + rolling features

    Args:
        art: Trained hybrid artifact with prophet + rf
        horizon: Number of months ahead
        start_idx: First forecast date

    Returns:
        pd.DataFrame with Prophet baseline and RF-corrected forecast
    """
    m = art["prophet"]
    rf = art["rf"]
    feats = art["rf_features"]

    # Prophet base
    future = m.make_future_dataframe(periods=horizon, freq="MS")
    fc = m.predict(future)
    fc = fc[fc["ds"] >= start_idx].iloc[:horizon].copy()
    base_idx = pd.DatetimeIndex(fc["ds"], freq="MS")

    # Reconstruct lags using last observed y + Prophet predictions
    hist = m.history.rename(columns={"ds": "ds", "y": "y"}).sort_values("ds")
    last_two = hist["y"].values[-2:].tolist()
    future_vals = last_two + fc["yhat"].tolist()
    ser = pd.Series(future_vals)

    # Compose feature frame aligned to future horizon
    f = pd.DataFrame(index=base_idx)
    f["month_num"] = base_idx.month
    f["year"] = base_idx.year
    f["lag_1"] = ser.shift(1).iloc[-horizon:].values
    f["lag_2"] = ser.shift(2).iloc[-horizon:].values
    f["rolling_mean_3"] = ser.rolling(3).mean().iloc[-horizon:].values
    f["rolling_std_3"] = ser.rolling(3).std(ddof=0).iloc[-horizon:].values
    f["prophet_yhat"] = fc["yhat"].values

    # RF correction on residuals
    rf_corr = rf.predict(f[feats])

    return pd.DataFrame({
        "yhat": fc["yhat"].values,
        "yhat_lower": fc["yhat_lower"].values,
        "yhat_upper": fc["yhat_upper"].values,
        "yhat_corrected": fc["yhat"].values + rf_corr
    }, index=base_idx)


# -------------------------------------------------------------------
# Routes (FastAPI endpoints)
# -------------------------------------------------------------------
@app.get("/health")
def health():
    """
    Health check endpoint.

    Returns:
        {"status": "ok"} if the service is up.
    """
    return {"status": "ok"}


@app.post("/train", response_model=TrainResponse, tags=["training"])
def train(req: TrainRequest):
    """
    Train one or more forecasting models for a given occupation.

    Request body:
        {
          "occupation": "data_scientist",
          "methods": ["sarimax", "rf_recursive"],
          "train_until": "2023-12-01"   # optional cutoff
        }

    Behavior:
    - Loads dataset for the given occupation
    - Fits specified model(s) on history (up to train_until if provided)
    - Stores trained artifacts in the REGISTRY
    - Returns which models were trained and the last training date
    """
    df = load_df(req.occupation, train_until=req.train_until)
    if df.empty:
        raise HTTPException(400, "No data after filtering.")

    trained = []
    for method in req.methods:
        key = (req.occupation, method)
        if method == "rf_direct":
            REGISTRY[key] = train_rf_direct(df, horizon=24, train_until=req.train_until)
        else:
            REGISTRY[key] = train_method(df, method, req.train_until)
        trained.append(method)

    last_date = df.index.max().date()
    return TrainResponse(
        occupation=req.occupation,
        trained_methods=trained,
        train_last_date=last_date,
    )


@app.post("/forecast", response_model=ForecastResponse, tags=["forecast"])
def forecast(req: ForecastRequest):
    """
    Generate forecasts using a previously trained model.

    Request body:
        {
          "occupation": "data_scientist",
          "method": "sarimax",
          "horizon": 12,
          "start_after_last": true
        }

    Behavior:
    - Looks up trained model in REGISTRY
    - Fails with 400 if no model found (must call /train first)
    - Forecast horizon months ahead starting after last training date
      (or from start_date if specified and start_after_last=false)
    - Returns forecast values and ground truth history
    """
    df = load_df(req.occupation, train_until=None)
    if df.empty:
        raise HTTPException(400, "No data available.")
    last_obs = df.index.max()

    key = (req.occupation, req.method)
    art = REGISTRY.get(key)

    # Fail if model not already trained
    if art is None:
        raise HTTPException(
            status_code=400,
            detail=f"No trained model found for occupation='{req.occupation}', method='{req.method}'. "
                   f"Please call /train first."
        )

    # Determine forecast start index
    if req.start_after_last:
        if "train_until" in art and art["train_until"]:
            # model was trained up to this cutoff
            train_until = pd.to_datetime(art["train_until"])
            start_idx = train_until.replace(day=1) + pd.DateOffset(months=1)
        else:
            # no cutoff given, forecast after full dataset
            start_idx = (last_obs + pd.DateOffset(months=1)).replace(day=1)
    else:
        # explicit start_date requested
        start_idx = pd.to_datetime(req.start_date or last_obs).replace(day=1)

    # Dispatch forecast
    if req.method == "sarimax":
        out = forecast_sarimax(art, req.horizon, start_idx)
    elif req.method == "prophet":
        out = forecast_prophet(art, req.horizon, start_idx)
    elif req.method == "rf_recursive":
        out = forecast_rf_recursive(art, req.horizon, start_idx)
    elif req.method == "rf_direct":
        out = forecast_rf_direct(art, req.horizon, start_idx)
    elif req.method == "hybrid_prophet_rf":
        out = forecast_hybrid_prophet_rf(art, req.horizon, start_idx)
    else:
        raise HTTPException(400, f"Unknown method {req.method}")

    # Normalize forecast DataFrame
    out = out.copy()
    out.index.name = "ds"
    out = out.reset_index()
    out["ds"] = out["ds"].dt.date   # convert to datetime.date for Pydantic
    
    # Ground truth = history of share_index from dataset until train_until date
    if "train_until" in art and art["train_until"]:
        truth = df.loc[:pd.to_datetime(art["train_until"])]
    else:
        truth = df
    truth = truth.reset_index()[["month", "share_index"]].rename(columns={"month": "ds"})
    truth["ds"] = truth["ds"].dt.strftime("%Y-%m-%d")

    # Build response objects
    ground_truth = [GroundTruthPoint(**row) for row in truth.to_dict(orient="records")]
    forecast_points = [ForecastPoint(**row) for row in out.to_dict(orient="records")]

    return ForecastResponse(
        occupation=req.occupation,
        method=req.method,
        train_last_date=pd.to_datetime(
            art.get("train_until", df.index.max().date())
        ).date(),
        forecast_start=min(out["ds"]).isoformat(),
        forecast_end=max(out["ds"]).isoformat(),
        ground_truth=ground_truth,
        forecast=forecast_points,
    )


@app.get("/models", tags=["models"])
def list_models():
    """
    List all currently trained models in memory (REGISTRY).

    Returns:
        {
          "models": [
             {
               "occupation": "data_scientist",
               "method": "rf_direct",
               "train_until": "2024-12-01",
               "trained_horizon": 24
             }
          ],
          "count": 1
        }
    """
    items = []
    for (occupation, method), art in REGISTRY.items():
        item = {
            "occupation": occupation,
            "method": method,
            "train_until": art.get("train_until"),
        }
        if method == "rf_direct":
            item["trained_horizon"] = art.get("trained_horizon")
        items.append(item)
    return JSONResponse(content={"models": items, "count": len(items)})

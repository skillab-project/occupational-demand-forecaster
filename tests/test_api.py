# tests/test_api.py
import datetime as dt
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main


# -------------------------
# Helpers / shared fixtures
# -------------------------

def _fake_df() -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"share_index": np.linspace(100, 200, len(idx))}, index=idx)
    df.index.name = "month"   # <-- critical for forecast endpoint
    return df


@pytest.fixture(autouse=True)
def _clean_registry():
    main.REGISTRY.clear()
    yield
    main.REGISTRY.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


# ------------
# Basic checks
# ------------

def test_health_ok(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_models_empty_initially(client: TestClient):
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 0
    assert body["models"] == []


# ----------------------------------------
# Forecast: no model trained -> HTTP 400
# ----------------------------------------

def test_forecast_without_training_returns_400(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Your endpoint touches data loading; stub it to avoid filesystem access
    monkeypatch.setattr(main, "load_df", lambda occupation, train_until=None: _fake_df())

    payload = {
        "occupation": "software_developer",
        "method": "sarimax",
        "horizon": 6,
        "start_after_last": True,
    }
    r = client.post("/forecast", json=payload)
    assert r.status_code == 400
    assert "No trained model found" in r.json()["detail"]


# -----------------------
# Training happy-path
# -----------------------

def test_train_validation_unknown_method_422(client: TestClient):
    payload = {"occupation": "software_developer", "methods": ["not_a_method"]}
    r = client.post("/train", json=payload)
    assert r.status_code == 422


def test_train_with_stubbed_algorithms_creates_registry_and_returns_last_date(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    # Stub data loader
    monkeypatch.setattr(main, "load_df", lambda occupation, train_until=None: _fake_df())

    # Stub SARIMAX trainer to be instant
    def fake_train_sarimax(df: pd.DataFrame, train_until: Optional[str]) -> Dict[str, Any]:
        return {
            "model": "stub-sarimax",
            "train_until": train_until or df.index.max().date().isoformat(),
            "last_obs": df.index.max().date().isoformat(),
        }

    monkeypatch.setattr(main, "train_sarimax", fake_train_sarimax)

    payload = {
        "occupation": "software_developer",
        "methods": ["sarimax"],
        "train_until": "2023-12-01",
    }
    r = client.post("/train", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["occupation"] == "software_developer"
    assert body["trained_methods"] == ["sarimax"]
    assert body["train_last_date"] == "2023-12-01"

    # Registry should list our artifact
    r2 = client.get("/models")
    assert r2.status_code == 200
    models = r2.json()["models"]
    assert len(models) == 1
    assert models[0]["occupation"] == "software_developer"
    assert models[0]["method"] == "sarimax"
    assert models[0]["train_until"] == "2023-12-01"


# -----------------------
# Forecast happy-path
# -----------------------

def test_forecast_happy_path_with_stubbed_forecast(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    # Avoid touching the datasets folder
    monkeypatch.setattr(main, "load_df", lambda occupation, train_until=None: _fake_df())

    df = _fake_df()
    last_obs = df.index.max().date().isoformat()

    main.REGISTRY[("software_developer", "sarimax")] = {
        "model": "stub-sarimax",
        "train_until": last_obs,
        "last_obs": last_obs,
        "df": df,
    }

    def fake_forecast_sarimax(artifact, horizon: int, start_idx):
        # Index is monthly DatetimeIndex named 'month'; no 'ds' column.
        idx = pd.date_range(start_idx, periods=horizon, freq="MS")
        df = pd.DataFrame({"yhat": np.arange(1, horizon + 1, dtype=float)}, index=idx)
        df.index.name = "month"  # critical for reset_index(names="month") and .dt usage downstream
        return df

    monkeypatch.setattr(main, "forecast_sarimax", fake_forecast_sarimax)

    payload = {
        "occupation": "software_developer",
        "method": "sarimax",
        "horizon": 3,
        "start_after_last": True,
    }
    r = client.post("/forecast", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["occupation"] == "software_developer"
    assert body["method"] == "sarimax"
    assert len(body["forecast"]) == 3
    assert body["forecast"][0]["yhat"] == 1.0
    assert "forecast_start" in body and "forecast_end" in body

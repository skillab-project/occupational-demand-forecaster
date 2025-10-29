# SKILLAB Occupational Demand Forecaster

FastAPI microservice for occupational demand forecasting, developed in the context of the **SKILLAB** project.

It provides multiple forecasting methods on occupational job ad data (currently for "Applications programmers", "Software developers", "Systems analysts", "Web and multimedia developers", "Chemical engineers", "Chemists", "Environmental protection professionals"):

- **SARIMAX**
- **Prophet** (if installed)
- **Random Forest (recursive)**
- **Random Forest (direct multi-horizon)**
- **Hybrid Prophet + RF**

---

## 🚀 Getting Started

### Requirements

- Python 3.9+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

Example `requirements.txt`:
```txt
fastapi
uvicorn
pydantic
pandas
numpy
scikit-learn
statsmodels
prophet  # optional, can be skipped if not needed
pytest
httpx
```

### Run the service

```bash
uvicorn main:app --reload
```

API will be available at:

- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## 📂 Dataset Format

The service expects CSV files named:

```
datasets/total_ads_per_month_{occupation}.csv
```

Each file must include the following columns:

- `month`: YYYY-MM-DD (first day of month)
- `total_jobs`: Total job ads in the market
- `occupation_jobs`: Job ads specific to the given occupation

The service computes a normalized target:
```text
share_index = occupation_jobs / total_jobs
```

---

## 📡 API Endpoints

### Health Check
```bash
curl http://127.0.0.1:8000/health
```

Response:
```json
{"status": "ok"}
```

---

### Train Models
Train one or more forecasting models for an occupation.

```bash
curl -X POST http://127.0.0.1:8000/train   -H "Content-Type: application/json"   -d '{
        "occupation": "Chemists",
        "methods": ["sarimax", "prophet", "rf_recursive", "rf_direct", "hybrid_prophet_rf"],
        "train_until": "2024-12-31"
      }'
```

Response:
```json
{
  "occupation": "Chemists",
  "trained_methods": ["sarimax", "prophet", "rf_recursive", "rf_direct", "hybrid_prophet_rf"],
  "train_last_date": "2024-12-31"
}
```

---

### Forecast
Generate forecasts using a trained model.

```bash
curl -X POST http://127.0.0.1:8000/forecast   -H "Content-Type: application/json"   -d '{
        "occupation": "Chemists",
        "method": "sarimax",
        "horizon": 12,
        "start_after_last": true
      }'
```

Response:
```json
{
  "occupation": "Chemists",
  "method": "sarimax",
  "train_last_date": "2024-12-31",
  "forecast_start": "2025-01-01",
  "forecast_end": "2025-12-01",
  "ground_truth": [
    {"ds": "2018-07-01", "share_index": 0.0123},
    {"ds": "2018-08-01", "share_index": 0.0131}
  ],
  "forecast": [
    {"ds": "2025-01-01", "yhat": 0.0135, "yhat_lower": 0.011, "yhat_upper": 0.016},
    {"ds": "2025-02-01", "yhat": 0.0138, "yhat_lower": 0.011, "yhat_upper": 0.016}
  ]
}
```

---

### List Models
Inspect which models are currently trained and stored in memory.

```bash
curl http://127.0.0.1:8000/models
```

Response:
```json
{
  "models": [
    {
      "occupation": "Chemists",
      "method": "sarimax",
      "train_until": "2024-12-31"
    },
    {
      "occupation": "Chemists",
      "method": "rf_direct",
      "train_until": "2024-12-31",
      "trained_horizon": 24
    }
  ],
  "count": 2
}
```

---

## ⚠️ Notes

- `/forecast` will **fail** with `400` if no trained model exists for the given `(occupation, method)`. You must call `/train` first.
- `Prophet` is optional: if not installed, Prophet-based methods will return HTTP 501.
- Models are stored **in memory only**. Restarting the service clears the registry.
- RF Direct models are trained for a fixed horizon (default = 24). Forecast requests longer than this will fail unless retrained.

---

## 📜 License

TBA

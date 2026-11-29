# Alya Bathla — owned files

S24CSEU1783 · Service lead · GitHub `alyabathla28`

| Status | File or folder | Responsibility |
| --- | --- | --- |
| Done | `app/__init__.py`, `app/main.py` | FastAPI `GET /health` and `POST /predict` service |
| Done | `tests/test_api.py` | 8 TestClient API and validation tests |
| Done | `tests/test_model.py` | 10 model, MAE and training-logic tests |
| Done | `tests/test_monitoring.py` | 11 PSI, promotion-rule and prediction tests |
| Done | `Dockerfile` | Python 3.12-slim API container, image `mp003-api:1.0` |
| Done | `.dockerignore` | Docker build exclusions |
| Done | `requirements.txt` | scikit-learn, joblib, mlflow, fastapi, uvicorn, httpx pinned with `==` |

## API rules (implemented)

- `GET /health` returns `{"status": "ok", "model_loaded": true}`.
- `POST /predict` accepts exactly: `panel_area_m2`, `sunshine_hours`,
  `temp_c`, `dust_days`, `panel_age_yr`, `cloud_cover_pct`, `roof_type`, and
  `area` (`extra="forbid"`).
- Pydantic schema: `panel_age_yr` `Field(..., le=30)` and `temp_c`
  `Field(..., ge=6)`; invalid values get HTTP 422 before reaching the model.
- 503 if the model file is missing.

## Container

```bash
docker build -t mp003-api:1.0 .
docker run -p 8000:8000 mp003-api:1.0     # http://localhost:8000/docs
```

Dependencies are installed before the code is copied (cached layer); the
container runs as a non-root user and serves uvicorn on `0.0.0.0:8000`.

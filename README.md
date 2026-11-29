# Rooftop Solar Energy Forecasting — Lucknow

**Group G120 · Problem MP003 · SCSE3040 MLOps Mini Project**

An end-to-end MLOps pipeline that predicts the daily energy output (kWh) of
rooftop solar panels for the **Lucknow Rooftop Solar Cooperative**, so that
members can schedule heavy loads for sunny hours and spot under-performing
panels.

[![CI](https://github.com/arpit-k16/G120_MP003_Rooftop-Solar-Energy-Lucknow-/actions/workflows/ci.yml/badge.svg)](https://github.com/arpit-k16/G120_MP003_Rooftop-Solar-Energy-Lucknow-/actions/workflows/ci.yml)
[![Live API](https://img.shields.io/badge/live%20API-Render-46E3B7)](https://mp003-api.onrender.com/docs)
![Python](https://img.shields.io/badge/python-3.12-blue)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458)
![DVC](https://img.shields.io/badge/data-DVC-945DD6)
![pytest](https://img.shields.io/badge/tests-35%20passing-0A9EDC)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/container-Docker-2496ED)
![Kubernetes](https://img.shields.io/badge/deploy-Kubernetes-326CE5)
![Stage](https://img.shields.io/badge/stage%204-complete-brightgreen)

## Results at a glance

| Question | Answer |
| --- | --- |
| Data problems found in `train.csv` | **5 of 7**: unit mix-up, sentinel 999, 32 duplicates, 13 target typos, spelling variants (no leak, no stuck sensor) |
| Rows after cleaning | 1,032 → **1,000** |
| Best model | **Ridge regression (alpha 1.0)**, cross-validated MAE **1.42 kWh**, validation MAE **1.56 kWh** |
| Registered model | `mp003-solar-energy` **version 1 = `@champion`**, version 2 = retrained (not promoted) |
| Most drifted feature (PSI) | **`panel_age_yr`**, PSI 3.84 (panels in `later.csv` are about twice as old) |
| Worst-served area | **Industrial**, v1 MAE 5.14 kWh on `later.csv` |
| v1 vs v2 on the last 30% of `later.csv` | 4.336 vs 3.863 kWh: **10.9%** better, rule needs 15% → **keep v1** |
| Holdout predictions | **250 / 250** rows in `predictions/holdout_predictions.csv` |
| Tests | **35 passing** on every push (GitHub Actions) |

## Live demo

The service is deployed from this repository's `Dockerfile` on Render's free plan:

| | |
| --- | --- |
| Interactive API docs | **https://mp003-api.onrender.com/docs** |
| Health check | https://mp003-api.onrender.com/health → `{"status":"ok","model_loaded":true}` |

Open `/docs` → **POST /predict** → **Try it out** → **Execute**. The free instance
sleeps after 15 minutes idle; the first request then takes about 50 seconds.
The bare URL has no page and answers `{"detail":"Not Found"}`, which is expected.

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [Live demo](#live-demo)
- [Overview](#overview)
- [Team](#team)
- [Project status](#project-status)
- [Pipeline](#pipeline)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Getting started](#getting-started)
- [Data quality findings](#data-quality-findings)
- [Cleaned-data contract](#cleaned-data-contract)
- [Model training and MLflow](#model-training-and-mlflow)
- [Configuration](#configuration)
- [Testing](#testing)
- [Prediction service](#prediction-service)
- [Monitoring, retraining and final prediction](#monitoring-retraining-and-final-prediction)
- [Reproduce everything](#reproduce-everything)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)

---

## Overview

| | |
| --- | --- |
| **Client** | Lucknow Rooftop Solar Cooperative (fictional) |
| **Task** | Regression: predict `energy_kwh`, the energy produced in a day |
| **Metric** | MAE (Mean Absolute Error, in kWh) |
| **Training data** | `train.csv`, January–June 2026, 1,032 rows, intentionally messy |
| **Drift data** | `later.csv`, July–August 2026, 300 clean rows |
| **Holdout** | `holdout_features.csv`, September 2026, 250 rows, no target |

Full problem statement: [`PROBLEM.md`](PROBLEM.md). Course rules and marking:
[`STUDENT_HANDBOOK.md`](STUDENT_HANDBOOK.md).

## Team

| Enrolment no. | Member | Role | Owns |
| --- | --- | --- | --- |
| S24CSEU1793 | Arpit Kumar | Data lead | DVC, data checks, cleaning, data findings — [details](ARPITKUMAR_OWNED_FILES.md) |
| S24CSEU2215 | Rahul Nagilla | Model lead | Training, MLflow, champion model, holdout predictions — [details](Rahul_Nagilla_OWNED_FILES.md) |
| S24CSEU1783 | Alya Bathla | Service lead | FastAPI service, API/model/monitoring tests, Docker — [details](ALYA_OWNED_FILES.md) |
| S24CSEU1771 | Aman Bansal | Ops lead | CI, Kubernetes, logging, drift monitoring, retraining — [details](Aman_Bansal_OWNED_FILES.md) |

Hand-off order between roles: [`TEAM_OWNERSHIP.md`](TEAM_OWNERSHIP.md).

## Project status

| Stage | Scope | Owner | Status |
| --- | --- | --- | --- |
| 1 | Repository, DVC, seven data-quality checks, cleaning, data part of `findings.yaml` | Arpit | ✅ Complete |
| 2 | Model pipeline, MLflow tracking (6 runs), registered `@champion` model | Rahul | ✅ Complete |
| 3 | FastAPI service, Dockerfile, GitHub Actions CI, Kubernetes manifests, JSON logging | Alya, Aman | ✅ Complete |
| 4 | PSI drift, MAE per area, retrain v2, promotion decision, holdout predictions | Aman, Rahul | ✅ Complete |

## Pipeline

```mermaid
flowchart LR
    A[train.csv<br/>DVC-tracked] --> B[data_checks.py<br/>7 checks]
    B --> C[reports/findings.yaml]
    A --> D[cleaning.py]
    B --> D
    D --> E[train_clean.csv<br/>1,000 rows]
    E --> F[train.py<br/>5 candidates + MLflow]
    F --> G[v1 @champion<br/>models/model.joblib]
    G --> H[FastAPI /predict<br/>app/main.py]
    H --> I[Docker image<br/>mp003-api:1.0]
    I --> K8[Kubernetes<br/>3 replicas]
    I --> R[Render<br/>live demo]
    J[later.csv] --> M[monitoring.py<br/>PSI, MAE by area, v2]
    G --> M
    M --> C
    G --> P[predict.py]
    P --> L[holdout_predictions.csv]
```

## Repository structure

```text
.
├── README.md                     # this file
├── PROBLEM.md                    # problem statement (from the course)
├── STUDENT_HANDBOOK.md           # course rules and marking
├── GROUP.md                      # group and members
├── TEAM_OWNERSHIP.md             # roles and hand-off order
├── *_OWNED_FILES.md              # each member's files and responsibilities
├── params.yaml                   # all paths, columns and thresholds
├── requirements.txt              # pinned dependencies
├── .dvc/  .dvcignore             # DVC configuration
├── data/
│   └── raw/
│       ├── train.csv.dvc         # DVC pointer (CSV itself is not in git)
│       ├── later.csv.dvc         # DVC pointer
│       └── holdout_features.csv  # committed directly (no target)
├── src/
│   └── solar_ml/
│       ├── __init__.py
│       ├── config.py             # loads params.yaml and data files
│       ├── data_checks.py        # detects the seven data problems
│       ├── cleaning.py           # fixes them, writes the cleaned dataset
│       ├── model.py              # preprocessing + regressor pipeline
│       ├── train.py              # MLflow runs, registers v1 as @champion
│       ├── evaluate.py           # MAE, MAE per area, model loading
│       ├── logging_utils.py      # one JSON log line per record, to stdout
│       ├── monitoring.py         # PSI drift, MAE per area, v2 retrain, promotion rule
│       └── predict.py            # @champion -> holdout_predictions.csv
├── app/
│   ├── __init__.py
│   └── main.py                   # FastAPI: GET /health, POST /predict
├── tests/
│   ├── conftest.py
│   ├── test_data_checks.py       # data checks and cleaning
│   ├── test_model.py             # pipeline, MAE and training logic
│   ├── test_api.py               # TestClient: endpoints, client rules, logs
│   └── test_monitoring.py        # PSI, date split, promotion rule, predictions
├── Dockerfile                    # python:3.12-slim image mp003-api:1.0
├── .dockerignore
├── k8s/
│   ├── deployment.yaml           # mp003-api, 3 replicas, probes on /health
│   └── service.yaml              # mp003-svc, port 80 -> 8000
├── mlflow.db                     # MLflow tracking + model registry (SQLite)
├── models/
│   └── model.joblib              # the @champion pipeline the API loads
├── predictions/
│   └── holdout_predictions.csv   # record_id,prediction for all 250 holdout rows
├── .github/workflows/ci.yml      # runs pytest on every push
└── reports/
    ├── data_checks.json          # raw output of data_checks.py
    ├── train_summary.json        # every candidate's scores and the chosen one
    ├── monitoring.json           # Stage 4 numbers and the promotion decision
    └── findings.yaml             # the form read by the marking tool
```

## Dataset

| Column | Unit | Description |
| --- | --- | --- |
| `record_id` | text | Unique id of the record |
| `date` | YYYY-MM-DD | Date of the record |
| `panel_area_m2` | m² | Panel area |
| `sunshine_hours` | hours | Hours of bright sunshine |
| `temp_c` | °C | Maximum temperature |
| `dust_days` | days | Days since the panels were last cleaned |
| `panel_age_yr` | years | Age of the panels |
| `cloud_cover_pct` | % | Cloud cover at noon |
| `roof_type` | text | `flat`, `sloped` or `tin` |
| `area` | text | `Old City`, `New Colony` or `Industrial` |
| `energy_kwh` | kWh | **Target**: energy produced in the day |

The raw CSVs are versioned with **DVC**, not git. `train.csv.dvc` records the
MD5 of the original file (`d8d15d2aea399d09c28acaeb7f52332a`); `dvc status`
confirms a local copy is unchanged. Never open and re-save `train.csv` in
Excel — it changes the hash.

## Getting started

### Prerequisites

- **Python 3.12** (`pandas==2.2.3` has no wheels for 3.13/3.14; Docker and CI also use 3.12)
- Git, and DVC for checking the data files

### Setup

```bash
git clone https://github.com/arpit-k16/G120_MP003_Rooftop-Solar-Energy-Lucknow-.git
cd G120_MP003_Rooftop-Solar-Energy-Lucknow-
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

No DVC remote is configured, so copy `train.csv` and `later.csv` from the
course zip into `data/raw/`, then verify them against the committed hashes:

```bash
dvc status        # "Data and pipelines are up to date." means the files match
```

### Run the data checks and cleaning

```bash
export PYTHONPATH=src                       # Windows PowerShell: $env:PYTHONPATH="src"
python -m solar_ml.data_checks              # prints the 7 results, writes reports/data_checks.json
python -m solar_ml.cleaning                 # writes data/processed/train_clean.csv (1,000 rows)
```

## Data quality findings

Every finding below is produced by `src/solar_ml/data_checks.py` and recorded in
[`reports/findings.yaml`](reports/findings.yaml). Counts are on `train.csv` as
given (1,032 rows).

| Problem | Present | Finding | How it was detected |
| --- | :---: | --- | --- |
| Leaking column | No | — | Every feature exists in the holdout file; max \|correlation\| with the target is 0.19 |
| Unit mix-up | Yes | `panel_area_m2` in `New Colony` is in cm², factor **10000** | Group median ≈ 358,000 vs ≈ 33.5 elsewhere; snapped to the exact m² → cm² conversion |
| Sentinel value | Yes | `sunshine_hours` = **999** in **63** rows | `value_counts()` against known sentinels; real range is 2–11 h |
| Duplicate rows | Yes | **32** extra copies | `df.duplicated().sum()` |
| Stuck sensor | No | — | Sorted by date, no value repeats across 7+ days (longest run: 4 rows in one day) |
| Target typos | Yes | **13** rows of `energy_kwh` typed 10× too big | Largest gap in the sorted target: 49.78 → 131.2 |
| Spelling variants | Yes | `roof_type`, **3** true levels | 18 raw spellings normalised to `flat`, `sloped`, `tin` (as in `later.csv`) |

## Cleaned-data contract

`src/solar_ml/cleaning.py` applies the fixes in this order and writes
`data/processed/train_clean.csv` (not committed; regenerate it with the
command above):

1. Drop duplicate rows (1,032 → 1,000).
2. Map `roof_type` spellings to `flat` / `sloped` / `tin`.
3. Divide New Colony's `panel_area_m2` by 10000.
4. Replace `sunshine_hours` = 999 with the median of the real readings (6.2 h).
5. Divide the typo targets by 10.

**For model training:**

| | Columns |
| --- | --- |
| Numeric features | `panel_area_m2`, `sunshine_hours`, `temp_c`, `dust_days`, `panel_age_yr`, `cloud_cover_pct` |
| Categorical features | `roof_type`, `area` |
| Target | `energy_kwh` |
| Not features | `record_id`, `date` |

MLflow runs must log `data_sha256`, the SHA-256 of the original `train.csv`:
`5c46ec426e4f50f0469d970dee5d671889d90f06b97538f99b5f0221c8f8c3a5`
(`solar_ml.config.file_sha256()` computes it).

## Model training and MLflow

```bash
python -m solar_ml.train        # run once; PYTHONPATH=src as above
python -m solar_ml.evaluate     # MAE of models/model.joblib, overall and per area
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

`train.py` cleans `train.csv`, holds back 20% of the cleaned rows, and logs one
MLflow run per candidate setting in `params.yaml` to the experiment
`mp003-solar-energy`. Each run logs `data_sha256`, `cv_mae` (5-fold MAE on the
other 80%) and `mae_val` (MAE on the held-back 20%).

| Run | Model | cv_mae (kWh) | mae_val (kWh) |
| --- | --- | ---: | ---: |
| `ridge_a0.1` | Ridge, alpha 0.1 | 1.425 | 1.555 |
| **`ridge_a1`** | **Ridge, alpha 1.0** | **1.424** | **1.555** |
| `ridge_a10` | Ridge, alpha 10 | 1.428 | 1.558 |
| `random_forest` | 300 trees, depth 10 | 2.138 | 2.176 |
| `gradient_boosting` | 300 trees, lr 0.05, depth 3 | 1.690 | 1.730 |

The relationship is close to linear, so Ridge wins. The best setting is refit
on all 1,000 cleaned rows as run `v1_ridge_a1`, registered as
**`mp003-solar-energy` version 1** with the alias **`@champion`**, and saved to
`models/model.joblib`. The run id is written to the `tracking` block of
`reports/findings.yaml`. Version 2 is reserved for the Stage 4 retrain
(`train.py` refuses to register again without `--force`).

The pipeline scales the numeric columns and one-hot encodes `roof_type` and
`area`, so the model takes the eight raw API fields directly.

## Configuration

All settings live in [`params.yaml`](params.yaml) and are read with
`yaml.safe_load` in `src/solar_ml/config.py`:

| Section | Holds |
| --- | --- |
| `data` | Paths to the raw, holdout and cleaned files |
| `columns` | Id, date, target, group, numeric and categorical columns |
| `data_checks` | Thresholds: sentinel candidates, unit factors, minimum stuck run, leak correlation, typo gap |
| `reports` | Output paths for the data-check results and findings |
| `mlflow` | Tracking URI, experiment, registered model name, champion alias |
| `model` | Validation split, CV folds, seed, and the candidate settings |
| `monitoring` | PSI bins, the 70% split of `later.csv`, the 15% promotion threshold |
| `predictions` | Output path of the holdout predictions |

## Testing

```bash
pytest -q
```

| File | Tests | Covers |
| --- | ---: | --- |
| `tests/test_data_checks.py` | 6 | all seven detectors (including the two absent problems) and cleaning |
| `tests/test_model.py` | 10 | MAE, the pipeline for each model type, unseen categories, candidate selection, joblib round trip, findings filling |
| `tests/test_api.py` | 8 | `/health`, `/predict`, both client rules at their edges, missing/extra/wrong-type fields, one JSON log line, 503 without a model |
| `tests/test_monitoring.py` | 11 | PSI, the date split, the promotion rule at 15%, filling `findings.yaml`, holdout predictions never negative |
| **Total** | **35** | |

The suite builds small synthetic datasets inside each test, so it runs without
the CSVs (as CI requires). It covers all seven detectors, including the two
problems absent from our data, an end-to-end cleaning run, the model
pipeline, the MAE helpers, candidate selection, and the API through FastAPI's
`TestClient` (a tiny model is trained inside the test). GitHub Actions runs it
on every push.

## Prediction service

`app/main.py` serves the `@champion` model from `models/model.joblib`
(override with the `MODEL_PATH` environment variable).

| Endpoint | Returns |
| --- | --- |
| `GET /health` | `{"status": "ok", "model_loaded": true}` |
| `POST /predict` | `{"prediction": 34.739, "unit": "kWh"}` (for the example body below) |

The request body must have exactly these eight fields: `panel_area_m2`,
`sunshine_hours`, `temp_c`, `dust_days`, `panel_age_yr`, `cloud_cover_pct`,
`roof_type`, `area`. The client's two rules sit in the pydantic schema, so a bad
request gets **HTTP 422** and never reaches the model:

| Rule | Schema |
| --- | --- |
| `panel_age_yr` above 30 is impossible | `Field(..., le=30)` |
| `temp_c` below 6 is a typing mistake | `Field(..., ge=6)` |

Missing fields, extra fields (`extra="forbid"`) and wrong types also give 422.
If the model file is missing, `/predict` answers 503.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000      # open http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"panel_area_m2":34.5,"sunshine_hours":7.2,"temp_c":31,"dust_days":12,"panel_age_yr":6.5,"cloud_cover_pct":40,"roof_type":"flat","area":"Old City"}'
```

### Logging

`src/solar_ml/logging_utils.py` writes **one JSON line per prediction** to
stdout (never to a file), with the prediction, latency and non-personal panel
details:

```json
{"timestamp": "2026-11-26T16:04:45.132+00:00", "level": "INFO", "logger": "mp003-api", "message": "prediction", "event": "prediction", "prediction_kwh": 34.739, "latency_ms": 3.2, "roof_type": "flat", "area": "Old City", "panel_area_m2": 34.5, "panel_age_yr": 6.5}
```

### Docker

```bash
docker build -t mp003-api:1.0 .
docker run -p 8000:8000 mp003-api:1.0
```

`python:3.12-slim`; `requirements.txt` is copied and installed **before** the
code so the dependency layer is cached; runs as a non-root user; `EXPOSE 8000`;
uvicorn on `0.0.0.0:8000`. `.dockerignore` keeps data, MLflow files, tests and
git history out of the image.

### Kubernetes

```bash
kubectl apply -f k8s/
kubectl get pods -l app=mp003-api        # 3 pods
kubectl port-forward svc/mp003-svc 8080:80
```

| Item | Value |
| --- | --- |
| Deployment | `mp003-api`, **3** replicas, image `mp003-api:1.0`, container port 8000 |
| Service | `mp003-svc`, port 80 → targetPort 8000, selector `app: mp003-api` (matches the pod labels) |
| Readiness probe | `GET /health`, starts after 5 s, every 10 s |
| Liveness probe | `GET /health`, starts after 20 s (waits longer), every 20 s |

### CI

`.github/workflows/ci.yml` runs on every push: Python 3.12, `pip install -r
requirements.txt`, `pytest`.

## Monitoring, retraining and final prediction

```bash
python -m solar_ml.monitoring   # PSI, MAE per area, v2 retrain, promotion rule (run once)
python -m solar_ml.predict      # @champion -> predictions/holdout_predictions.csv
```

Two months after v1 went live, `later.csv` (July–August, 300 rows) arrived.
`monitoring.py` compares it with cleaned `train.csv` and writes the results to
`reports/findings.yaml` and `reports/monitoring.json`.

**1. Drift (PSI, 10 bins cut at the deciles of cleaned train.csv)**

| Column | PSI | |
| --- | ---: | --- |
| **`panel_age_yr`** | **3.837** | **major shift: mean age 7.8 → 15.3 years** |
| `sunshine_hours` | 0.151 | moderate |
| `cloud_cover_pct` | 0.055 | stable |
| `temp_c` | 0.050 | stable |
| `dust_days` | 0.028 | stable |
| `panel_area_m2` | 0.027 | stable |

Most drifted feature: **`panel_age_yr`**. The cooperative's panels in the new
data are much older than anything v1 was trained on.

**2. v1 on later.csv, per area**

| Area | MAE (kWh) |
| --- | ---: |
| **Industrial** | **5.135** |
| Old City | 3.207 |
| New Colony | 2.946 |

Worst-served group: **Industrial**. v1's MAE on all of `later.csv` is 4.19 kWh,
against 1.42 on its training data.

**3–4. Retrain and promotion rule**

`later.csv` is sorted by date. v2 (the same Ridge, alpha 1.0) is trained on
cleaned `train.csv` plus the first 70% (210 rows, 1 Jul – 14 Aug), and both
models are scored on the last 30% (90 rows, 14–31 Aug).

| Model | MAE on last 30% (kWh) |
| --- | ---: |
| v1 (`@champion`, version 1) | 4.336 |
| v2 (version 2) | 3.863 |

v2 is 10.9% better. The client's rule needs at least 15% (v2 ≤ 0.85 × v1 =
3.685), so the decision is **keep**: v2 is logged with `data_sha256` and
registered as **version 2**, and `@champion` stays on version 1.

**5. Final prediction**

`predict.py` runs the champion on all 250 rows of `holdout_features.csv` and
writes `predictions/holdout_predictions.csv` with exactly `record_id,prediction`.
Predictions are floored at 0 kWh: energy cannot be negative (`later.csv`'s lowest
target is 0), and the linear model dips below 0 for two very old, cloudy panels.

## Reproduce everything

With the venv active, `PYTHONPATH=src` set, and `train.csv` / `later.csv` in `data/raw/`:

| Step | Command | Output |
| --- | --- | --- |
| 1 | `pytest -q` | 35 passed |
| 2 | `python -m solar_ml.data_checks` | the seven results → `reports/data_checks.json` |
| 3 | `python -m solar_ml.cleaning` | 1,032 → 1,000 rows → `data/processed/train_clean.csv` |
| 4 | `python -m solar_ml.train` | 6 MLflow runs, v1 registered as `@champion`, `models/model.joblib` (run once) |
| 5 | `python -m solar_ml.evaluate` | MAE overall and per area |
| 6 | `python -m solar_ml.monitoring` | PSI, MAE per area, v2, decision (run once; `--no-mlflow` only prints) |
| 7 | `python -m solar_ml.predict` | 250 rows → `predictions/holdout_predictions.csv` |
| 8 | `uvicorn app.main:app --port 8000` | API at http://localhost:8000/docs |
| 9 | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | runs and registry at http://127.0.0.1:5000 |

Steps 4 and 6 refuse to run twice, so the registry keeps exactly version 1
(v1) and version 2 (v2).

## Known limitations

- **Old panels are extrapolated.** Training panels are 0–15 years old; `later.csv`
  and the holdout reach 22.7 years. A linear model's error grows there, which is
  why Industrial (most old panels) is served worst. A non-linear model or more
  recent training data would help.
- **The API does not floor predictions at 0.** `predict.py` does, but `/predict`
  can return a small negative kWh for very old, very cloudy panels.
- **No DVC remote.** The `.dvc` files prove the data's identity; the CSVs
  themselves are shared from the course zip.
- **MLflow model files stay local.** `mlflow.db` (runs, metrics, registry) is
  committed, but `mlruns/` is not, so the API loads `models/model.joblib`.

## Contributing

- Every member commits their own work from their **own GitHub account**.
- Work in the files listed in your `*_OWNED_FILES.md`; ask for review before
  changing another member's files.
- Never commit raw CSVs (except `holdout_features.csv`) or anything in `data/processed/`.
- Keep every library in `requirements.txt` pinned with `==`.
- Run `pytest` before pushing.
- Pull before you start (`git pull --rebase origin main`) to avoid conflicts.

---

*Academic project for SCSE3040 MLOps · Faculty: Pulkit Dwivedi · Batch 59.
The client and data are fictional.*

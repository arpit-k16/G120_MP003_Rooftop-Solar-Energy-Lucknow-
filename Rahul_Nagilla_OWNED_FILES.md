# Rahul Nagilla — owned files

S24CSEU2215 · Model lead · GitHub `RahulNagilla01`

| Status | File or folder | Responsibility |
| --- | --- | --- |
| Done | `params.yaml` (`mlflow`, `model`, `monitoring`, `predictions`) | Training, MLflow, monitoring and prediction settings |
| Done | `src/solar_ml/model.py` | Pipeline: scaler + one-hot encoder + regressor |
| Done | `src/solar_ml/train.py` | MLflow runs, model selection, registry, `@champion` |
| Done | `src/solar_ml/evaluate.py` | MAE, MAE per area, model loading |
| Done | `src/solar_ml/predict.py` | `@champion` → holdout predictions |
| Done | `mlflow.db` | SQLite MLflow tracking database and model registry |
| Done | `models/model.joblib` | Service-ready champion model |
| Done | `reports/train_summary.json` | Every candidate's scores and the chosen setting |
| Done | `reports/monitoring.json`, `reports/findings.yaml` (`tracking`, `monitoring`) | Stage 2 and Stage 4 results |
| Done | `predictions/holdout_predictions.csv` | Final holdout predictions, 250 rows |

## Results

- 5 candidate settings, each one MLflow run with `data_sha256`, `cv_mae` and `mae_val`.
- Best: **Ridge, alpha 1.0** (cv_mae 1.424, mae_val 1.555 kWh), refit on all
  1,000 clean rows as run `v1_ridge_a1` (`fead458789d142a4a7e2909c2706c3c9`).
- Registered as `mp003-solar-energy` **version 1** with alias **`@champion`**.
- Stage 4: v2 retrained and registered as **version 2**; 10.9% better on the
  last 30% of `later.csv`, below the 15% rule, so **v1 stays champion**.
- 250 holdout predictions, floored at 0 kWh.

Dependency: uses the cleaned-data contract supplied by the data lead.

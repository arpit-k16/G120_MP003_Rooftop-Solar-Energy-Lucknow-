# Aman Bansal — owned files

S24CSEU1771 · Ops lead · GitHub `amanbansal-cllg`

| Status | File or folder | Responsibility |
| --- | --- | --- |
| Done | `.github/workflows/ci.yml` | Push-triggered workflow: Python 3.12, install requirements, `pytest` |
| Done | `k8s/deployment.yaml` | `mp003-api`, 3 replicas, image `mp003-api:1.0`, readiness and liveness probes |
| Done | `k8s/service.yaml` | `mp003-svc`, port 80 → 8000, selector `app: mp003-api` |
| Done | `src/solar_ml/logging_utils.py` | JSON logging, one line per prediction to stdout |
| Done | `src/solar_ml/monitoring.py` | PSI, MAE per area, v2 retraining, promotion rule |
| Shared | `reports/findings.yaml` (`monitoring`) | Monitoring and promotion results |

## Results

| Check | Result |
| --- | --- |
| CI | green on every push, 35 tests |
| Probes | readiness on `/health` after 5 s; liveness on `/health` after 20 s (waits longer) |
| Most drifted feature | `panel_age_yr`, PSI 3.8367 |
| Worst-served group | `Industrial`, v1 MAE 5.1351 kWh |
| v1 / v2 on last 30% of `later.csv` | 4.3356 / 3.8629 kWh (10.9% better) |
| Decision | **keep** (rule needs at least 15%) |

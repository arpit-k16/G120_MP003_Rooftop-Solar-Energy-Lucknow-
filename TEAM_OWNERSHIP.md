# Team ownership and hand-offs

This is an ownership guide. Course-required deliverables stay in their
canonical repository paths. All four stages are complete.

| Owner | Workspace | Delivered |
| --- | --- | --- |
| Arpit Kumar (`arpit-k16`) | `data/`, `src/solar_ml/` config, checks, cleaning, README | DVC metadata, 7 reproducible data checks, cleaned-data contract (1,000 rows), data portion of findings |
| Rahul Nagilla (`RahulNagilla01`) | `src/solar_ml/` model, train, evaluate, predict; `models/`; `predictions/`; `mlflow.db` | 6 tracked runs, `@champion` (version 1), v2 (version 2, not promoted), 250 holdout predictions |
| Alya Bathla (`alyabathla28`) | `app/`, `tests/`, `Dockerfile`, `requirements.txt` | validated API with the two client rules, TestClient tests, container |
| Aman Bansal (`amanbansal-cllg`) | `.github/`, `k8s/`, logging and monitoring code | green CI, Kubernetes manifests, JSON logs, drift and retraining evidence |

## Shared hand-off order

1. Data lead documents the cleaned feature and target contract.
2. Model lead supplies the serialized champion model and inference expectations.
3. Service lead integrates that model behind the API and tests it.
4. Ops lead validates the container, CI, Kubernetes manifests, monitoring and retraining outputs.

Use pull requests or peer review before merging work that crosses another
member's ownership boundary.

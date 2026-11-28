"""Stage 4: drift monitoring, retraining v2 and the promotion rule (PROBLEM.md section 7).

What it does, in order:
  1. PSI (10 bins) for every numeric column: cleaned train.csv vs later.csv.
     The column with the highest PSI is the most drifted feature.
  2. v1 (models/model.joblib, the current @champion) is scored on later.csv
     separately for each value of `area`. The highest MAE is the worst-served group.
  3. later.csv is sorted by date. v2 is trained on cleaned train.csv plus the
     first 70% of it, with the same model setting as v1.
  4. v1 and v2 are compared on the last 30%. Client's rule: promote v2 only if
     its MAE there is at least 15% lower than v1's.
  5. v2 is logged to MLflow (with data_sha256) and registered as version 2.
     If promoted it becomes @champion and replaces models/model.joblib.
  6. The monitoring block of reports/findings.yaml and reports/monitoring.json
     are filled from these numbers.

Run once, from the repo root, AFTER train.py:   python -m solar_ml.monitoring
(PYTHONPATH=src). Use --no-mlflow to see the numbers without touching mlflow.db.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from solar_ml.cleaning import clean_train
from solar_ml.config import ROOT, file_sha256, load_csv, load_params, resolve
from solar_ml.evaluate import evaluate, mae_by_group
from solar_ml.model import build_pipeline, split_xy


# --- drift --------------------------------------------------------------------
def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of `actual` against the reference `expected`.

    Bin edges are the deciles of the reference (the outer edges are open), so each
    bin holds about 10% of the training rows. PSI = sum((a - e) * ln(a / e)) over
    bins, with empty bins floored at `eps`. Rule of thumb: < 0.1 stable,
    0.1-0.25 moderate shift, > 0.25 major shift.
    """
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, eps, None), np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
              bins: int = 10) -> dict[str, float]:
    return {c: round(psi(reference[c], current[c], bins), 4) for c in columns}


# --- retraining ---------------------------------------------------------------
def split_by_date(df: pd.DataFrame, date_col: str, fraction: float = 0.7):
    """Sort by date (stable) and cut into the first `fraction` and the rest."""
    ordered = df.sort_values(date_col, kind="stable").reset_index(drop=True)
    cut = int(round(len(ordered) * fraction))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def promotion_decision(mae_v1: float, mae_v2: float, min_improvement: float = 0.15) -> str:
    """'promote' only if v2's MAE is at least `min_improvement` lower than v1's."""
    return "promote" if mae_v2 <= mae_v1 * (1 - min_improvement) + 1e-12 else "keep"


def v1_setting(params: dict) -> dict:
    """The setting chosen in Stage 2 (reports/train_summary.json), so v2 matches v1."""
    path = resolve("reports/train_summary.json")
    if path.exists():
        sel = json.loads(path.read_text(encoding="utf-8"))["selected"]
        return {"name": sel["name"], "type": sel["type"], "params": sel["params"]}
    cand = params["model"]["candidates"][0]
    return {"name": cand["name"], "type": cand["type"], "params": cand.get("params", {})}


def retrain(clean: pd.DataFrame, later_fit: pd.DataFrame, setting: dict, params: dict):
    data = pd.concat([clean, later_fit[clean.columns]], ignore_index=True)
    pipe = build_pipeline(setting["type"], setting["params"], params,
                          params["model"].get("random_state", 42))
    return pipe.fit(*split_xy(data, params))


def run_checks(clean: pd.DataFrame, later: pd.DataFrame, v1, params: dict) -> tuple[dict, object]:
    """All Stage 4 numbers (no MLflow). Returns (results, v2 model)."""
    cols, mon = params["columns"], params["monitoring"]
    psis = psi_table(clean, later, cols["numeric"], mon["psi_bins"])
    groups = mae_by_group(v1, later, params)
    fit, check = split_by_date(later, cols["date"], mon["later_fit_fraction"])
    setting = v1_setting(params)
    v2 = retrain(clean, fit, setting, params)
    m1, m2 = evaluate(v1, check, params), evaluate(v2, check, params)
    results = {
        "psi": psis,
        "most_drifted_feature": max(psis, key=psis.get),
        "mae_by_group": groups,
        "worst_served_group": max(groups, key=groups.get),
        "mae_v1_on_check": round(m1, 4),
        "mae_v2_on_check": round(m2, 4),
        "improvement": round(1 - m2 / m1, 4),
        "decision": promotion_decision(m1, m2, mon["min_improvement"]),
        "v2_setting": setting,
        "rows": {"clean_train": len(clean), "later_fit": len(fit), "later_check": len(check),
                 "check_from": str(check[cols["date"]].min()), "check_to": str(check[cols["date"]].max())},
    }
    return results, v2


# --- findings.yaml ------------------------------------------------------------
_LINE = re.compile(r"^(?P<ind>\s*)(?P<key>'[^']*'|\"[^\"]*\"|[\w.-]+):(?P<val>[^#\r\n]*?)"
                   r"(?P<com>\s*#[^\r\n]*)?(?P<eol>\r?\n)?$")


def _fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return "null" if v is None else str(v).lower()
    if isinstance(v, (int, float)):
        return repr(round(float(v), 4))
    return f'"{v}"'


def update_findings_monitoring(path: Path, results: dict) -> None:
    """Fill the `monitoring:` block of findings.yaml in place, keeping comments."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    inside, section = False, None
    for i, line in enumerate(lines):
        if re.match(r"^monitoring:\s*(#.*)?$", line.rstrip("\r\n")):
            inside = True
            continue
        if not inside:
            continue
        if line.strip() and not line.startswith((" ", "\t")):
            break
        m = _LINE.match(line)
        if not m:
            continue
        key = m.group("key").strip("'\"")
        depth = len(m.group("ind"))
        if depth <= 2:
            section = key if not m.group("val").strip() else None
            value = results.get(key) if section is None else None
        else:
            value = (results.get(section) or {}).get(key) if section else None
        if value is None or isinstance(value, dict):
            continue
        lines[i] = (f"{m.group('ind')}{m.group('key')}: {_fmt(value)}"
                    f"{m.group('com') or ''}{m.group('eol') or ''}")
    path.write_text("".join(lines), encoding="utf-8")


# --- main ---------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-mlflow", action="store_true", help="only print the numbers")
    ap.add_argument("--force", action="store_true",
                    help="register v2 even if the model already has 2+ versions")
    args = ap.parse_args(argv)

    os.chdir(ROOT)
    params = load_params()
    mf, mon = params["mlflow"], params["monitoring"]
    model_path = resolve(params["model"]["output_path"])
    train, later, holdout = (load_csv(n, params) for n in ("train", "later", "holdout"))
    clean = clean_train(train, later, holdout, params)
    v1 = joblib.load(model_path)

    results, v2 = run_checks(clean, later, v1, params)
    print(json.dumps({k: v for k, v in results.items() if k != "v2_setting"}, indent=2))
    if args.no_mlflow:
        return 0

    import mlflow
    from mlflow.tracking import MlflowClient

    from solar_ml.train import _log_model, update_findings_tracking

    mlflow.set_tracking_uri(mf["tracking_uri"])
    client = MlflowClient()
    name = mf["registered_model_name"]
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        print(f"'{name}' has no version 1 yet: run python -m solar_ml.train first.")
        return 1
    if len(versions) >= 2 and not args.force:
        print(f"'{name}' already has {len(versions)} versions; v2 exists. Use --force to add another.")
        return 1
    mlflow.set_experiment(mf["experiment_name"])

    setting = results["v2_setting"]
    X_all, _ = split_xy(clean, params)
    with mlflow.start_run(run_name=f"v2_{setting['name']}_retrain") as run:
        mlflow.set_tags({"stage": "v2", "model_type": setting["type"], "decision": results["decision"],
                         "trained_on": "cleaned train.csv + first 70% of later.csv (by date)"})
        mlflow.log_params({
            "data_sha256": file_sha256(resolve(params["data"]["train"])),
            "model_type": setting["type"],
            **{f"hp_{k}": v for k, v in setting["params"].items()},
            "n_rows_clean": results["rows"]["clean_train"],
            "n_rows_later_fit": results["rows"]["later_fit"],
            "n_rows_later_check": results["rows"]["later_check"],
            "psi_bins": mon["psi_bins"], "min_improvement": mon["min_improvement"],
        })
        mlflow.log_metrics({
            "mae_v1_on_check": results["mae_v1_on_check"],
            "mae_v2_on_check": results["mae_v2_on_check"],
            "improvement": results["improvement"],
            **{f"psi_{c}": v for c, v in results["psi"].items()},
            **{"mae_later_v1_" + re.sub(r"\W+", "_", g).lower(): v
               for g, v in results["mae_by_group"].items()},
        })
        info = _log_model(mlflow, v2, X_all, name)
        run_id = run.info.run_id

    version = getattr(info, "registered_model_version", None)
    if version is None:
        mine = [v for v in client.search_model_versions(f"name='{name}'") if v.run_id == run_id]
        version = max(int(v.version) for v in mine)
    version = int(version)
    client.set_model_version_tag(name, str(version), "role", "v2")
    client.set_model_version_tag(name, str(version), "decision", results["decision"])

    if results["decision"] == "promote":
        client.set_registered_model_alias(name, mf["champion_alias"], version)
        joblib.dump(v2, model_path)
        update_findings_tracking(resolve(params["reports"]["findings"]), {"champion_version": version})
        print(f"PROMOTED: v{version} is now @{mf['champion_alias']}; models/model.joblib replaced")
    else:
        print(f"KEPT v1 as @{mf['champion_alias']}: v{version} registered but not promoted "
              f"({results['improvement']:.1%} better, rule needs {mon['min_improvement']:.0%})")

    results.update({"v2_run_id": run_id, "v2_version": version})
    update_findings_monitoring(resolve(params["reports"]["findings"]), results)
    resolve(mon["report"]).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("findings.yaml monitoring block filled; reports/monitoring.json written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

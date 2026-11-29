"""Final prediction: the @champion model on every row of holdout_features.csv.

Writes predictions/holdout_predictions.csv with exactly two columns,
`record_id,prediction`, one row per holdout record (PROBLEM.md section 8).

The champion is models/model.joblib, which monitoring.py keeps equal to the
@champion alias (it is replaced only when v2 is promoted). On the laptop where
training ran, --registry loads models:/<name>@champion from MLflow instead.

Run, from the repo root, AFTER monitoring.py:   python -m solar_ml.predict
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from solar_ml.config import load_csv, load_params, resolve
from solar_ml.model import feature_columns


def make_predictions(model, holdout: pd.DataFrame, params: dict) -> pd.DataFrame:
    """One prediction per holdout row, nothing dropped or cleaned.

    Energy cannot be negative (later.csv's lowest target is exactly 0 kWh), so a
    linear model's extrapolation below 0 for very old, cloudy panels is floored at 0.
    """
    id_col = params["columns"]["id"]
    preds = np.clip(model.predict(holdout[feature_columns(params)]), 0, None)
    out = pd.DataFrame({"record_id": holdout[id_col].to_numpy(),
                        "prediction": pd.Series(preds).round(4).to_numpy()})
    check_predictions(out, holdout, params)
    return out


def check_predictions(out: pd.DataFrame, holdout: pd.DataFrame, params: dict) -> None:
    id_col = params["columns"]["id"]
    assert list(out.columns) == ["record_id", "prediction"], out.columns
    assert len(out) == len(holdout), (len(out), len(holdout))
    assert out["record_id"].tolist() == holdout[id_col].tolist(), "record_id order changed"
    assert out["prediction"].notna().all(), "blank predictions"
    assert (out["prediction"] >= 0).all(), "negative energy"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--registry", action="store_true",
                    help="load models:/<name>@champion from MLflow instead of models/model.joblib")
    args = ap.parse_args(argv)

    params = load_params()
    if args.registry:
        from solar_ml.evaluate import load_champion
        model = load_champion(params)
    else:
        model = joblib.load(resolve(params["model"]["output_path"]))

    holdout = load_csv("holdout", params)
    out = make_predictions(model, holdout, params)
    path = resolve(params["predictions"]["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{len(out)} predictions -> {path.relative_to(resolve('.'))}")
    print(out["prediction"].describe().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for Stage 4: PSI, the date split, the promotion rule, findings filling
and holdout predictions. Small data is built inline (no CSVs, no MLflow)."""

import numpy as np
import pandas as pd
import pytest

from solar_ml.config import load_params
from solar_ml.model import build_pipeline, feature_columns
from solar_ml.monitoring import (promotion_decision, psi, psi_table, run_checks,
                                 split_by_date, update_findings_monitoring)
from solar_ml.predict import make_predictions

PARAMS = load_params()


def make_rows(n, seed, age_shift=0.0, start="2026-01-01"):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"R{seed}{i:04d}" for i in range(n)],
        "date": pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d"),
        "panel_area_m2": rng.uniform(8, 60, n).round(1),
        "sunshine_hours": rng.uniform(2, 11, n).round(1),
        "temp_c": rng.uniform(12, 46, n).round(1),
        "dust_days": rng.integers(0, 31, n),
        "panel_age_yr": (rng.uniform(0, 15, n) + age_shift).round(1),
        "cloud_cover_pct": rng.integers(0, 91, n),
        "roof_type": rng.choice(["flat", "sloped", "tin"], n),
        "area": rng.choice(["Old City", "New Colony", "Industrial"], n),
    })
    df["energy_kwh"] = (40 - 1.2 * df.panel_age_yr - 0.15 * df.cloud_cover_pct
                        + rng.normal(0, 0.5, n)).round(2)
    return df


def test_psi_is_near_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.05
    assert psi(ref, rng.normal(2, 1, 2000)) > 1.0


def test_psi_table_flags_the_shifted_column():
    train, later = make_rows(400, 1), make_rows(200, 2, age_shift=8)
    table = psi_table(train, later, PARAMS["columns"]["numeric"], bins=10)
    assert set(table) == set(PARAMS["columns"]["numeric"])
    assert max(table, key=table.get) == "panel_age_yr"


def test_split_by_date_sorts_then_cuts_70_30():
    df = make_rows(100, 3).sample(frac=1, random_state=0)  # shuffled
    first, last = split_by_date(df, "date", 0.7)
    assert len(first) == 70 and len(last) == 30
    assert first["date"].max() <= last["date"].min()


@pytest.mark.parametrize("v1,v2,expected", [
    (10.0, 8.5, "promote"),   # exactly 15% lower
    (10.0, 8.0, "promote"),
    (10.0, 8.6, "keep"),      # only 14% lower
    (10.0, 11.0, "keep"),     # worse
])
def test_promotion_rule(v1, v2, expected):
    assert promotion_decision(v1, v2, 0.15) == expected


def test_run_checks_gives_every_findings_value():
    train, later = make_rows(300, 4), make_rows(120, 5, age_shift=6, start="2026-07-01")
    v1 = build_pipeline("ridge", {"alpha": 1.0}, PARAMS).fit(train[feature_columns(PARAMS)],
                                                            train["energy_kwh"])
    res, v2 = run_checks(train, later, v1, PARAMS)
    assert res["most_drifted_feature"] == "panel_age_yr"
    assert res["worst_served_group"] in res["mae_by_group"]
    assert res["rows"]["later_fit"] == 84 and res["rows"]["later_check"] == 36
    assert res["decision"] in {"promote", "keep"}
    assert v2.predict(later[feature_columns(PARAMS)].head(3)).shape == (3,)


def test_update_findings_monitoring_fills_nested_and_quoted_keys(tmp_path):
    f = tmp_path / "findings.yaml"
    f.write_text(
        "tracking:\n  champion_version: 1\n"
        "monitoring:\n"
        "  psi:                     # cleaned train.csv vs later.csv, 10 bins\n"
        "    panel_age_yr: null\n"
        "    temp_c: null\n"
        "  most_drifted_feature: null\n"
        "  mae_by_group:            # v1 on later.csv, per value of area\n"
        "    'Old City': null\n"
        "    'New Colony': null\n"
        "  worst_served_group: null\n"
        "  mae_v1_on_check: null    # v1 on the last 30%\n"
        "  decision: null           # promote or keep\n", encoding="utf-8")
    update_findings_monitoring(f, {
        "psi": {"panel_age_yr": 3.8367, "temp_c": 0.0501},
        "most_drifted_feature": "panel_age_yr",
        "mae_by_group": {"Old City": 3.2074, "New Colony": 2.9464},
        "worst_served_group": "Old City", "mae_v1_on_check": 4.3356, "decision": "keep"})
    import yaml
    d = yaml.safe_load(f.read_text(encoding="utf-8"))["monitoring"]
    assert d["psi"] == {"panel_age_yr": 3.8367, "temp_c": 0.0501}
    assert d["mae_by_group"] == {"Old City": 3.2074, "New Colony": 2.9464}
    assert d["most_drifted_feature"] == "panel_age_yr" and d["decision"] == "keep"
    text = f.read_text(encoding="utf-8")
    assert "decision: \"keep\"           # promote or keep" in text


def test_holdout_predictions_have_every_record_id():
    train = make_rows(200, 6)
    holdout = make_rows(50, 7).drop(columns="energy_kwh")
    model = build_pipeline("ridge", {"alpha": 1.0}, PARAMS).fit(
        train[feature_columns(PARAMS)], train["energy_kwh"])
    out = make_predictions(model, holdout, PARAMS)
    assert list(out.columns) == ["record_id", "prediction"]
    assert out["record_id"].tolist() == holdout["record_id"].tolist()
    assert out["prediction"].notna().all()


def test_predictions_are_never_negative():
    class Neg:
        def predict(self, X):
            return np.full(len(X), -3.0)
    holdout = make_rows(5, 8).drop(columns="energy_kwh")
    assert (make_predictions(Neg(), holdout, PARAMS)["prediction"] == 0).all()

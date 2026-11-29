# Arpit Kumar — owned files

S24CSEU1793 · Data lead · GitHub `arpit-k16`

| Status | File or folder | Responsibility |
| --- | --- | --- |
| Done | `README.md` | Project overview, setup, and the results of every stage |
| Done | `params.yaml` (`data`, `columns`, `data_checks`, `reports`) | Paths, columns and data-check thresholds |
| Done | `requirements.txt` (initial pins) | pandas, numpy, PyYAML, pytest pinned with `==` |
| Done | `.dvc/config`, `.dvcignore` | DVC set up with `dvc init` |
| Done | `data/raw/train.csv.dvc` | DVC metadata (MD5) for the original training data |
| Done | `data/raw/later.csv.dvc` | DVC metadata for later-arriving data |
| Done | `data/raw/holdout_features.csv` | Holdout features, committed directly (handbook section 5) |
| Done | `src/solar_ml/__init__.py` | Python package initializer |
| Done | `src/solar_ml/config.py` | Reads `params.yaml`, resolves paths, loads CSVs, computes SHA-256 |
| Done | `src/solar_ml/data_checks.py` | Reproducible checks for all seven data problems |
| Done | `src/solar_ml/cleaning.py` | Applies the fixes; cleaned-data contract for the model |
| Done | `tests/conftest.py`, `tests/test_data_checks.py` | 6 tests for the detectors and cleaning (no CSVs needed) |
| Done | `reports/data_checks.json` | Output of `data_checks`, the evidence for findings |
| Done | `reports/findings.yaml` (`data_issues`) | Data-issues section filled from computed evidence |

## Results

| Problem | Present | Details |
| --- | :---: | --- |
| Leaking column | No | every feature is in the holdout file; max \|correlation\| 0.19 |
| Unit mix-up | Yes | `panel_area_m2`, `New Colony`, factor 10000 |
| Sentinel value | Yes | `sunshine_hours` = 999 in 63 rows |
| Duplicate rows | Yes | 32 extra copies |
| Stuck sensor | No | longest repeat: 4 rows on one day |
| Target typos | Yes | 13 rows of `energy_kwh` 10× too big |
| Spelling variants | Yes | `roof_type`, 3 true levels (18 raw spellings) |

Cleaning turns 1,032 raw rows into 1,000 clean rows
(`python -m solar_ml.cleaning`).

## Rules followed

1. Raw CSVs are never altered or re-saved in Excel.
2. Every finding comes from code in `src/`, not by hand.
3. Raw CSVs stay out of Git; only their `.dvc` metadata is committed.
4. Arpit commits only his own files, from his own GitHub account.

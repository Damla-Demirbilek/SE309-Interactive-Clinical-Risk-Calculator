# Contributions

SE309-25 · Interactive Clinical Risk Calculator

Every member commits their own work from their own GitHub account. This file, the README's "Who did what" section, notebook §9 and the report's Contributions section say the same thing and are checked against the commit history before submission.

Each member keeps their own section up to date from their own account (add a line when a piece of work is merged).

## Damla Demirbilek — @Damla-Demirbilek (220201044)

**Responsible for:** repository setup, data download, data schema, data preparation, data note and EDA, external validation (agreed extra feature for the 4th member), final submission on GitHub and STIX.

**Main files / parts:** `data/download_data.py`, `src/schema.py`, `src/data_prep.py`, `src/external_validation.py`, `tests/test_data_prep.py`, `models/external_metrics.json`; notebook title, §1–§5 and the external validation part of §7; README title, members, overview, data and folder structure; report: introduction, data note, external validation results.

**Done so far:**
- 2026-12-02 — repository structure, `.gitignore`, README v1, decision log, this file

## Caner Tüysüz — @Canertsz (230201081)

**Responsible for:** ZeroR baseline, models, evaluation, calibration, subgroup results, model card.

**Main files / parts:** `src/train.py`, `src/evaluate.py`, `src/plot_style.py`, `tests/test_model.py`, `models/risk_model.joblib`, `models/metrics.json`, `docs/model_card.md`; notebook §6 and §7 (results); report: modelling method and results.

**Done so far:**
- 2026-12-03 — ZeroR baseline (`src/train.py`), clinical metrics (`src/evaluate.py`) and their tests (`tests/test_model.py`); baseline and metric decisions in the decision log
- 2026-12-07 — draft logistic regression pipeline, first `models/risk_model.joblib` and `models/metrics.json` (with ZeroR block and placeholder risk bands), model tests
- 2026-12-07 — 5-fold stratified cross-validation in `src/train.py` (per-fold metrics, mean ± sd, out-of-fold risks) and its tests
- 2026-12-07 — shared figure style `src/plot_style.py` and its tests
- 2026-12-13 — logistic regression tuned and compared with random forest and gradient boosting (`models/model_comparison.json`); first real `models/risk_model.joblib` and `models/metrics.json`, with tests for the saved files
- 2026-12-15 — reduced model without `ca`, `thal`, `slope` (`models/risk_model_reduced.joblib`) for the external validation, and its tests
- 2026-12-15 — calibration check (`models/calibration.json`), threshold 0.25 and risk bands, calibration and risk-band tools in `src/evaluate.py`, and their tests
- 2026-12-15 — subgroup metrics (women / men, age < 55 / ≥ 55) with bootstrap 95% CIs (`models/subgroup_metrics.json`) and their tests
- 2026-12-21 — notebook §6 (model) and §7.1–7.2 (results, calibration, subgroups), README model settings and example output, ROC / calibration / subgroup figures; fixed the ZeroR numbers after the threshold change

## Zeynep Selin Buyruk — @ZeynepSelinBuyruk (230201030)

**Responsible for:** Streamlit app, input validation, intended use and limits, deployment, improvements from the usability test.

**Main files / parts:** `app/app.py`, `app/validation.py`, `app/pages/about_limits.py`, `tests/test_validation.py`; notebook §8; report: abstract, app and validation method, limitations, conclusion.

**Done so far:**
- 2026-12-02 — Streamlit app skeleton (`app/app.py`)
- 2026-12-03 — `app/validation.py`: type and range checks, rules read from `src/schema.py`
- 2026-12-04 — reviewed the final schema ranges and Hamit's CI, requirements and Colab PRs
- 2026-12-08 — `tests/test_validation.py` (35 tests) and numpy fix in `validate()`
- 2026-12-08 — form built from `src/schema.py` (13 fields, units, ranges, help texts) and the "not a diagnostic tool" warning
- 2026-12-12 — `validate()`: required fields and "not a possible value" checks from `possible_min`/`possible_max`
- 2026-12-15 — real model connected: `app/risk.py`, risk %, low / medium / high band from `metrics.json`, 19 tests

## Hamit İşcioğlu — @hamitiscioglu-cmd (230201073)

**Responsible for:** explainability, usability test with five users, tests and CI, Colab setup.

**Main files / parts:** `src/explain.py`, `tests/test_explain.py`, `tests/test_end_to_end.py`, `.github/workflows/tests.yml`, `requirements.txt`, `docs/usability/`, `video.md`; notebook setup cell and the explainability part of §7; report: explanation and usability method and results.

**Done so far:**
- 2026-12-04 — CI: GitHub Actions runs pytest on every PR (`.github/workflows/tests.yml`, `conftest.py`, `tests/test_smoke.py`)
- 2026-12-04 — `requirements.txt` with pinned versions (same as Colab)
- 2026-12-04 — `notebooks/project.ipynb` setup cell; CI and "Open in Colab" badges in the README

## Code review ring

Caner reviews Damla's PRs · Hamit reviews Caner's · Zeynep Selin reviews Hamit's · Damla reviews Zeynep Selin's.

# Contributions

SE309-25 · Interactive Clinical Risk Calculator

Every member commits their own work from their own GitHub account. This file, the README's "Who did what" section, notebook §9 and the report's Contributions section say the same thing and are checked against the commit history before submission.

Each member keeps their own section up to date from their own account (add a line when a piece of work is merged).

## Damla Demirbilek — @Damla-Demirbilek (220201044)

**Responsible for:** repository setup, data download, data schema, data preparation, data note and EDA, external validation (agreed extra feature for the 4th member), final submission on GitHub.

**Main files / parts:** `data/download_data.py`, `src/schema.py`, `src/data_prep.py`, `src/eda.py`, `src/external_validation.py`, `tests/test_data_prep.py`, `tests/test_eda.py`, `tests/test_external_validation.py`, `models/external_metrics.json`, `docs/data_note.md`, `docs/interfaces.md`, `docs/decisions.md`; notebook title, §1–§5 and §7.5 (external validation); README title, members, overview, data, folder structure and report note.

**Done so far:**
- 2026-12-02 — repository structure, `.gitignore`, README v1, decision log, this file
- 2026-12-03 — interface agreement between the parts (`docs/interfaces.md`)
- 2026-12-03 — `data/download_data.py`: downloads the four UCI centres (Cleveland 303, Hungary 294, Switzerland 123, VA 200 rows)
- 2026-12-07 — final variable schema `src/schema.py` (form range and possible range for every input)
- 2026-12-07 — first `load_clean()` for the first model, and the data note draft
- 2026-12-13 — `src/data_prep.py`: impossible values become missing, target, stratified split, external centres; 21 tests
- 2026-12-13 — exploratory data analysis (`src/eda.py`, notebook §4) and its tests
- 2026-12-13 — final data note (`docs/data_note.md`) and the decision to keep the two repeated rows
- 2026-12-15 — external validation module (`src/external_validation.py`): calibration-in-the-large, calibration slope, bootstrap 95% CIs; tests
- 2026-12-21 — external validation results for the full and the reduced model at threshold 0.25 (`models/external_metrics.json`)
- 2026-12-21 — README overview, data and folder structure

**How my part works:**
- **Download:** `python data/download_data.py` saves the four "processed" UCI files as CSV with the 14 column names. Cleveland goes to `data/heart_cleveland.csv`, the other centres to `data/external/`. The data is not committed.
- **Schema:** `src/schema.py` is the single place where the 13 inputs are defined: label, unit, form range (what the app accepts) and possible range (what can be a real measurement), or the allowed options. The model, the app and the validation all read it, so they cannot disagree.
- **Cleaning without statistics:** `clean_values()` only applies fixed rules: `?` and values outside the possible range (e.g. cholesterol 0) become missing, unknown category codes become missing. Nothing is learned from the data here, so there is no leakage.
- **Split first:** `load_clean()` makes the target (`num > 0`) and does one stratified 75/25 split of Cleveland (`random_state=42`): 227 training and 76 test patients, 46% with disease in both. Filling missing values, scaling and encoding happen later inside Caner's model pipeline, learned on the training set only.
- **External centres:** `load_external("hungary" | "switzerland" | "va")` cleans the other centres with the same rules and returns them whole; they are never used for training.
- **External validation:** `python -m src.external_validation` loads the saved full and reduced models, scores the three centres at the Cleveland threshold from `metrics.json` (0.25), and saves ROC-AUC, Brier, sensitivity, specificity, mean predicted vs observed risk, calibration slope and 1000-draw bootstrap 95% CIs to `models/external_metrics.json`. The models are never retrained.
- **Main result:** both models rank patients reasonably in other hospitals (ROC-AUC 0.70–0.89). The full model gives too low risks in all three, because `ca` and `thal` are usually missing there; the reduced model is much closer to the observed rates (slightly too high in Hungary, still too low in Switzerland and VA). Any use elsewhere would need local recalibration.
- **Tests:** `tests/test_data_prep.py`, `tests/test_eda.py` and `tests/test_external_validation.py` check the rules with small made-up tables, and check the real row counts and cleaning results when the data has been downloaded (CI downloads it).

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

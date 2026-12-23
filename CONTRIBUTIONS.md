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

## Zeynep Selin Buyruk — @ZeynepSelinBuyruk (230201030)

**Responsible for:** Streamlit app, input validation, intended use and limits, deployment, improvements from the usability test.

**Main files / parts:** `app/app.py`, `app/validation.py`, `app/risk.py`, `app/pages/about_limits.py`, `tests/test_validation.py`, `tests/test_risk.py`, `tests/test_about_page.py`, the live app on Streamlit Community Cloud; notebook §8 and conclusion; README "How to install and run"; report: abstract, app and validation method, limitations, conclusion.

**Done so far:**
- 2026-12-02 — Streamlit app skeleton (`app/app.py`)
- 2026-12-03 — `app/validation.py`: type and range checks, rules read from `src/schema.py`
- 2026-12-04 — reviewed the final schema ranges and Hamit's CI, requirements and Colab PRs
- 2026-12-08 — `tests/test_validation.py` (35 tests) and numpy fix in `validate()`
- 2026-12-08 — form built from `src/schema.py` (13 fields, units, ranges, help texts) and the "not a diagnostic tool" warning
- 2026-12-12 — `validate()`: required fields and "not a possible value" checks from `possible_min`/`possible_max`
- 2026-12-15 — real model connected: `app/risk.py`, risk %, low / medium / high band from `metrics.json`, 19 tests
- 2026-12-15 — About / Limits page (`app/pages/about_limits.py`): intended use, who the results do not apply to, data, test metrics next to ZeroR from `metrics.json`, risk bands; 5 tests
- 2026-12-15 — reviews of Hamit's PRs (#49, #55, #56)
- 2026-12-17 — app deployed on Streamlit Community Cloud: https://se309-heart-risk.streamlit.app/ (from a fork of this repository, because Community Cloud only lets repository admins deploy; the fork is synced after app changes on `main`)
- 2026-12-17 — reviews of Hamit's PRs (#81, #82)
- 2026-12-22 — contribution chart under the result ("What drives this estimate"), `top_reasons()` and `reasons_in_words()` in `app/risk.py`, 2 tests

**How my part works:**
- **Form (`app/app.py`).** The 13 fields are built in a loop from `src/schema.py`: numeric fields get the unit, the form range and a step (0.1 for ST depression), categorical fields show the option names but return the codes the model expects. Every field starts empty, so nothing is filled in by accident. The "not a diagnostic tool" warning is shown above the form and again under the result.
- **Validation (`app/validation.py`).** `validate(patient)` returns `(is_valid, errors)`. For each field, in form order, it checks: missing (None / NaN) → "is required"; not a number; outside `possible_min` / `possible_max` → "not a possible value, check for a typing error" (e.g. cholesterol 2400); outside the form range → "must be between … and …"; unknown option. One clear message per field; the rules come from `schema.py`, so the form, validation and `data_prep.py` cannot disagree. 42 tests in `tests/test_validation.py`.
- **Risk (`app/risk.py`, no Streamlit inside so it can be tested).** The form values become a one-row DataFrame in `FEATURE_NAMES` order and go to the saved pipeline (`models/risk_model.joblib`); `predict_proba(...)[0, 1]` is the risk. `risk_band()` reads the cut-offs from `metrics.json` (low < 25% ≤ medium < 75% ≤ high), so when Caner changed the bands the app followed without a code change. The model is loaded once (`st.cache_resource`).
- **Explanation in the app.** `top_reasons()` takes the 5 largest contributions from Hamit's `explain()`; the app draws them with `plot_contributions()` (red raises, blue lowers, the patient's value next to each label) and lists what raises and what lowers the risk in words, with a note that this is how the model uses the values, not what causes heart disease.
- **About / Limits page (`app/pages/about_limits.py`).** Streamlit shows it as a second page. It says what the tool is for, who the results do not apply to (from `docs/data_note.md`), the data source, the test metrics next to ZeroR and what the bands mean; all numbers are read from `metrics.json`.
- **Deployment.** Streamlit Community Cloud runs `app/app.py` on Python 3.12 with `requirements.txt` (scikit-learn 1.6.1, the version the model was saved with).

## Hamit İşcioğlu — @hamitiscioglu-cmd (230201073)

**Responsible for:** explainability, usability test with five users, tests and CI, Colab setup.

**Main files / parts:** `src/explain.py`, `tests/test_explain.py`, `tests/test_end_to_end.py`, `.github/workflows/tests.yml`, `requirements.txt`, `docs/usability/`, `video.md`; notebook setup cell and the explainability part of §7; report: explanation and usability method and results.

**Done so far:**
- 2026-12-04 — CI: GitHub Actions runs pytest on every PR (`.github/workflows/tests.yml`, `conftest.py`, `tests/test_smoke.py`)
- 2026-12-04 — `requirements.txt` with pinned versions (same as Colab)
- 2026-12-04 — `notebooks/project.ipynb` setup cell; CI and "Open in Colab" badges in the README

## Code review ring

Caner reviews Damla's PRs · Hamit reviews Caner's · Zeynep Selin reviews Hamit's · Damla reviews Zeynep Selin's.

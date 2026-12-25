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

**Main files / parts:** `src/train.py`, `src/evaluate.py`, `src/plot_style.py`, `tests/test_model.py`, `tests/test_plot_style.py`, `models/risk_model.joblib`, `models/risk_model_reduced.joblib`, `models/metrics.json`, `docs/model_card.md`; notebook §6, §7.1–7.2 and §9–10; README model settings, results and example output.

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
- 2026-12-23 — final model card with the external validation results (`docs/model_card.md`), notebook §9 (contributions) and §10 (libraries and AI tools)

**How my part works:**
- **Pipeline (`src/train.py`).** The risk model is a logistic regression in one scikit-learn pipeline: missing numeric values get the training median and are standardised, missing categories get the most frequent value and are one-hot encoded. Everything is learned together on the 227 training patients, so nothing leaks from the test set, and the app can send raw values to the saved file.
- **Baseline.** ZeroR always answers "no disease". It is right for 54% of the test patients but finds nobody who is ill, which is why we do not judge the model by accuracy.
- **Choosing the model.** 5-fold cross-validation on the training set compares logistic regression, random forest and gradient boosting by Brier score, because the app shows a percentage. The three are practically equal (0.124, 0.129, 0.132), so we keep the one that can be explained exactly.
- **Calibration.** We compare the predicted risk with the observed share of patients with disease. In cross-validation they match (46.2% vs 45.8%, slope 1.09), and Platt scaling did not lower the Brier score, so no extra step is added.
- **Threshold and bands.** We count a missed patient as 3 times as harmful as a false alarm, which gives 1 / (1 + 3) = 0.25. The bands use the same rule: low < 25% ≤ medium < 75% ≤ high. The 3 is our judgement, not a medical standard.
- **Subgroups.** Each training patient is scored by a model that did not see them, then the metrics are computed per group with bootstrap 95% intervals. The model finds 75% of the women with disease but 94% of the men; with only 16 such women the gap is uncertain, so we report it as a warning.
- **Reduced model.** The same model without `ca`, `thal` and `slope`, which are mostly missing in the other hospitals. Damla uses it in the external validation.
- **Tests and retraining.** `tests/test_model.py` checks the metrics by hand-made examples and that the saved models give valid risks. `python -m src.train --compare --subgroups --save` trains again and rewrites the files in `models/`.

## Zeynep Selin Buyruk — @ZeynepSelinBuyruk (230201030)

**Responsible for:** Streamlit app, input validation, intended use and limits, deployment, improvements from the usability test.

**Main files / parts:** `app/app.py`, `app/validation.py`, `app/risk.py`, `app/pages/about_limits.py`, `tests/test_validation.py`, `tests/test_risk.py`, `tests/test_about_page.py`, `tests/test_app.py`, the live app on Streamlit Community Cloud; notebook §8 and conclusion; README "How to install and run"; report: abstract, app and validation method, limitations, conclusion.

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
- 2026-12-22 — README "How to install and run"; reviews of Hamit's PRs (#90, #91)
- 2026-12-25 — notebook §8 Limitations and possible harms and the conclusion; cross-read of Hamit's parts (#102)
- 2026-12-25 — two improvements from the usability walkthrough (#69): an old result is hidden once a value changes, and a value outside the form range gets the message from `validate()`; `tests/test_app.py`

**How my part works:**
- **Form (`app/app.py`).** The 13 fields are built in a loop from `src/schema.py`: numeric fields get the unit and a step (0.1 for ST depression), with the allowed range in the help text, categorical fields show the option names but return the codes the model expects. Every field starts empty, so nothing is filled in by accident. The "not a diagnostic tool" warning is shown above the form and again under the result. Two changes came from the usability walkthrough (`docs/usability/findings.md`): the number fields have no `min_value` / `max_value`, because the browser would drop a value outside them and "2400" would be reported as missing, so `validate()` checks the range and explains it (F1); and the fields are no longer in an `st.form`, so the app sees every change and hides the old result until *Calculate risk* is pressed again (F2).
- **Validation (`app/validation.py`).** `validate(patient)` returns `(is_valid, errors)`. For each field, in form order, it checks: missing (None / NaN) → "is required"; not a number; outside `possible_min` / `possible_max` → "not a possible value, check for a typing error" (e.g. cholesterol 2400); outside the form range → "must be between … and …"; unknown option. One clear message per field; the rules come from `schema.py`, so the form, validation and `data_prep.py` cannot disagree. 42 tests in `tests/test_validation.py`.
- **Risk (`app/risk.py`, no Streamlit inside so it can be tested).** The form values become a one-row DataFrame in `FEATURE_NAMES` order and go to the saved pipeline (`models/risk_model.joblib`); `predict_proba(...)[0, 1]` is the risk. `risk_band()` reads the cut-offs from `metrics.json` (low < 25% ≤ medium < 75% ≤ high), so when Caner changed the bands the app followed without a code change. The model is loaded once (`st.cache_resource`).
- **Explanation in the app.** `top_reasons()` takes the 5 largest contributions from Hamit's `explain()`; the app draws them with `plot_contributions()` (red raises, blue lowers, the patient's value next to each label) and lists what raises and what lowers the risk in words, with a note that this is how the model uses the values, not what causes heart disease.
- **About / Limits page (`app/pages/about_limits.py`).** Streamlit shows it as a second page. It says what the tool is for, who the results do not apply to (from `docs/data_note.md`), the data source, the test metrics next to ZeroR and what the bands mean; all numbers are read from `metrics.json`.
- **Deployment.** Streamlit Community Cloud runs `app/app.py` on Python 3.12 with `requirements.txt` (scikit-learn 1.6.1, the version the model was saved with).

## Hamit İşcioğlu — @hamitiscioglu-cmd (230201073)

**Responsible for:** explainability, usability test (protocol; sessions not run, task walkthrough instead), tests and CI, Colab setup.

**Main files / parts:** `src/explain.py`, `tests/test_explain.py`, `tests/test_end_to_end.py`, `.github/workflows/tests.yml`, `requirements.txt`, `docs/usability/`, `video.md`; notebook setup cell and the explainability part of §7; report: explanation and usability method and results.

**Done so far:**
- 2026-12-04 — CI: GitHub Actions runs pytest on every PR (`.github/workflows/tests.yml`, `conftest.py`, `tests/test_smoke.py`)
- 2026-12-04 — `requirements.txt` with pinned versions (same as Colab)
- 2026-12-04 — `notebooks/project.ipynb` setup cell; CI and "Open in Colab" badges in the README
- 2026-12-08 — `src/explain.py`: per-patient contributions, tested with a toy model
- 2026-12-14 — Colab on Python 3.13 (requirements with wheels for 3.12 and 3.13, setup cell pins only scikit-learn); CI on 3.12 and 3.13 and runs the notebook from start to end
- 2026-12-14 — `explain.py` tested on the saved model; global importance (permutation importance vs mean |contribution|)
- 2026-12-14 — usability test protocol, scenario cards, SUS and session sheet (`docs/usability/`)
- 2026-12-16 — end-to-end test (`tests/test_end_to_end.py`); contribution chart; `src/usability.py`; notebook §7.3–7.4
- 2026-12-16 — reviews of Caner's PRs (#21, #44, #45, #46, #52, #76, #77, #78)
- 2026-12-21 — clean Colab run (Python 3.13), notebook 7.3 interpretation of the global importance results, README tests section
- 2026-12-23 — reviews of Caner's PRs (#86, #87, #88)
- 2026-12-25 — walkthrough of the six usability tasks on the deployed app and findings (`docs/usability/findings.md`); notebook 7.4 and README corrected: the sessions with participants were not run

**How my part works:**
- **Explanation (`src/explain.py`).** The risk model is a logistic regression, so its log-odds are a sum: intercept + coefficient × input for each model input. `explain(model, patient)` multiplies each coefficient by the patient's (standardised or one-hot) input and adds the one-hot columns of a categorical variable back into one value. The result is one contribution per variable in log-odds: positive raises the risk, negative lowers it, and intercept + all contributions gives back exactly the risk the app shows (tested in `tests/test_explain.py`). A missing value gets the contribution of the value the pipeline imputes.
- **Global importance.** `compare_importance()` ranks the variables two ways on the test set: the per-patient contributions averaged (mean |contribution|) and permutation importance (drop in ROC-AUC when one variable is shuffled, 30 repeats). Spearman's rank correlation shows how far the two agree.
- **Usability test (`docs/usability/`, `src/usability.py`).** Planned with five users (the sessions were not run; the tasks were walked through once on the deployed app, see `findings.md`), three fictional patients, six tasks (enter data, read the risk and band, name the top factors, fix a wrong value, see the effect of one change, find the limits). We record success / with help / failure, time and the 10-item SUS; `usability.py` turns `results.csv` into the SUS score (0–100) and the task table.
- **Tests and CI (`.github/workflows/tests.yml`).** Every PR to `main` runs pytest on Python 3.12 and 3.13 and runs the notebook from start to end; a PR can only be merged when both checks are green. `tests/test_end_to_end.py` follows the app's path: form values → `validate()` → model → risk, band and explanation.
- **Colab (`requirements.txt`, notebook setup cell).** Versions are pinned so Colab, CI and laptops agree; in Colab the setup cell only installs the scikit-learn version the saved model needs and keeps Colab's other libraries, so no restart is needed.

## Code review ring

Caner reviews Damla's PRs · Hamit reviews Caner's · Zeynep Selin reviews Hamit's · Damla reviews Zeynep Selin's.

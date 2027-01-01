# SE309-25 · Interactive Clinical Risk Calculator

[![tests](https://github.com/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/actions/workflows/tests.yml/badge.svg)](https://github.com/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/blob/main/notebooks/project.ipynb)

**Course:** SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27
**Topic code:** SE309-25   ·   **Working as:** Group (4 members)  
**Extension (groups of 3+):** usability test protocol for five users (sessions with participants not run) · model card  
**Agreed extra feature(s):** external validation on three other centres (Hungary, Switzerland, VA Long Beach) — extra analysis for the 4th member

> ⚠️ **Educational project only.** This calculator is not a diagnostic or treatment tool and must not be used for medical decisions.

## Members

| Name | Student no. | GitHub username |
|---|---|---|
| Damla Demirbilek | 220201044 | [@Damla-Demirbilek](https://github.com/Damla-Demirbilek) |
| Caner Tüysüz | 230201081 | [@Canertsz](https://github.com/Canertsz) |
| Zeynep Selin Buyruk | 230201030 | [@ZeynepSelinBuyruk](https://github.com/ZeynepSelinBuyruk) |
| Hamit İşcioğlu | 230201073 | [@hamitiscioglu-cmd](https://github.com/hamitiscioglu-cmd) |

## How to install and run

There are three ways to use the project. The live app needs nothing installed; the notebook runs in Google Colab; the last option runs everything on your own computer.

### 1. Live app (no installation)

Open **https://se309-heart-risk.streamlit.app/**, fill in the 13 fields of the patient form and press **Calculate risk**. The app shows the risk as a percentage, the risk band and the five values that raise or lower this patient's risk. The *About / Limits* page is in the sidebar. If the app has been idle, Streamlit may first show a "wake up" button; the app starts again in about a minute.

### 2. Notebook in Google Colab

1. Click the **Open in Colab** badge at the top of this page.
2. Run the first cell (*Setup*). It clones this repository, installs the scikit-learn version the saved model needs and downloads the UCI data. It takes about a minute and does not need a runtime restart.
3. Choose **Runtime → Run all**. Every section runs from start to end; figures are saved to `images/`.

### 3. On your own computer

You need Python 3.12 or 3.13 and Git.

~~~bash
git clone https://github.com/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator.git
cd SE309-Interactive-Clinical-Risk-Calculator
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
~~~

**Run the app:**

~~~bash
streamlit run app/app.py
~~~

The app opens at http://localhost:8501. It uses the saved model in `models/`, so it does not need the data download.

**Download the data** (needed for the notebook, for retraining and for some of the tests):

~~~bash
python data/download_data.py
~~~

**Notes**
- Keep scikit-learn at the version in `requirements.txt` (1.6.1): `models/risk_model.joblib` only loads with the version it was saved with.
- Start the app from the repository root, as above; `app/app.py` imports `src/` from there.

## Presentation video

<!-- Zeynep Selin — 24 Dec: video link (timestamps in video.md) -->

## What the project does

**Question.** Given 13 routine clinical and test values of an adult with chest pain, how likely is it that coronary angiography will show heart disease (more than 50% narrowing in at least one major vessel)?

**What we built.**
- A logistic-regression model trained on 227 of the 303 Cleveland Clinic patients in the public UCI Heart Disease data; the other 76 are kept for the test. Cleaning, filling missing values, scaling and encoding are all part of the model pipeline and are learned on the training set only.
- A Streamlit app ([live version](https://se309-heart-risk.streamlit.app/)): the user fills in a form, the app checks that every value is possible, and shows the risk as a percentage, a risk band (low / medium / high) and a chart of the values that raise or lower this patient's risk. An *About / Limits* page explains what the model can and cannot do.
- An evaluation that goes beyond accuracy: ROC-AUC, Brier score, sensitivity and specificity at the chosen threshold, calibration, and subgroup results with bootstrap confidence intervals.
- **Extension (group of 4):** a usability test protocol for five users (three fictional patients, six tasks, SUS questionnaire) and a model card. The sessions with participants were not run; the tasks were walked through once on the deployed app instead (notebook section 7.4, `docs/usability/findings.md`).
- **Extra analysis (4th member):** external validation. The model trained on Cleveland is tested, without retraining, on patients from Hungary, Switzerland and VA Long Beach to see how it behaves in other hospitals.

**Where to read the results.** This README is the project report: the settings and results of the model, the results in other hospitals and the contributions are below. The Colab notebook [`notebooks/project.ipynb`](notebooks/project.ipynb) has the full code, figures and discussion behind it and follows the course template: problem, data, setup, exploration, preparation, model, evaluation (with explanation, usability and external validation), limitations and conclusion.

Every result carries an "educational use only" warning: the model was built on patients from the 1980s who had already been referred for angiography, and it has not been tested for real clinical use.

## Data

| Dataset | Source | Use | Licence |
|---|---|---|---|
| UCI Heart Disease — Cleveland | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | Training and test | CC BY 4.0 |
| UCI Heart Disease — Hungary, Switzerland, VA Long Beach | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | External validation (extra analysis) | CC BY 4.0 |

> Only public data is used. No real patient records, and no identifiable health data is uploaded to online tools (AI chatbots included). Data files are not stored in this repository; `data/download_data.py` downloads them.

| Centre | Patients | Disease (`num > 0`) | Women | Main problems |
|---|---|---|---|---|
| Cleveland | 303 | 46% | 32% | 6 missing values (`ca` 4, `thal` 2) |
| Hungary | 294 | 36% | 28% | `ca`, `thal`, `slope` missing for most patients |
| Switzerland | 123 | 93% | 8% | cholesterol recorded as 0 for everyone; `ca` mostly missing |
| VA Long Beach | 200 | 74% | 3% | `ca`, `thal` mostly missing; about a quarter without exercise-test values |

- **Inputs:** 13 variables: age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression (`oldpeak`), ST slope, number of vessels coloured by fluoroscopy (`ca`) and thallium scan result (`thal`). Units, ranges and allowed options are defined once in [`src/schema.py`](src/schema.py) and used by both the model and the app.
- **Target:** `target = 1` if `num > 0` (any narrowing above 50% on the angiogram), otherwise 0.
- **Split:** Cleveland only, stratified 75/25 (`random_state=42`): 227 training and 76 test patients, 46% with disease in both. The three other centres are never used for training.
- **Cleaning:** `?` becomes missing; values that cannot be real (e.g. cholesterol 0, blood pressure 0) become missing; unusual but possible values are kept. Missing values are filled inside the model pipeline with values learned on the training set.
- **Who is not in the data:** only adults referred for angiography in four hospitals in the 1980s (age 28–77, few women). The model says nothing reliable about people without symptoms, younger or older patients, or other populations.

Full data note (who collected the data, why, the label, missingness mechanism, impossible values, leakage, consent): [`docs/data_note.md`](docs/data_note.md). Data decisions with dates: [`docs/decisions.md`](docs/decisions.md).

To download the data:

```bash
python data/download_data.py   # Cleveland -> data/heart_cleveland.csv, other centres -> data/external/
```

## Model settings and example output

**Settings** (reasons and dates in [`docs/decisions.md`](docs/decisions.md), code in [`src/train.py`](src/train.py)):

| Setting | Value |
|---|---|
| Model | Logistic regression, `C = 0.3`, chosen with 5-fold stratified cross-validation on the 227 training patients (lowest Brier score) |
| Preprocessing (inside the model pipeline) | Numeric: median imputation, standard scaling · Categorical: most-frequent imputation, one-hot encoding |
| Compared with | ZeroR baseline, random forest, gradient boosting |
| Calibration | None added: Platt scaling did not lower the cross-validated Brier score |
| Threshold | 0.25: a missed patient counts as 3 times as harmful as an unnecessary further test (our judgement) |
| Risk bands | Low < 25% ≤ medium < 75% ≤ high |
| Reduced model | Same model without `ca`, `thal` and `slope`, for the external validation |
| Random seed | 42 |

**Results** in Cleveland, at the 0.25 threshold:

| | ROC-AUC | Brier | Sensitivity | Specificity |
|---|---|---|---|---|
| Risk model, test set (76 patients) | 0.95 | 0.093 | 0.94 | 0.63 |
| Risk model, cross-validation (227 patients) | 0.90 | 0.124 | 0.91 | 0.64 |
| Reduced model, test set | 0.93 | 0.115 | 0.97 | 0.61 |
| ZeroR baseline, test set | 0.50 | 0.248 | 0.00 | 1.00 |

The test set is small, so we take the cross-validation values as the more careful estimate. The model misses women with heart disease more often than men (sensitivity 0.75 vs 0.94, only 16 women with disease) and gives more false alarms from age 55. In other hospitals it works less well: see the results in other hospitals below. The [model card](docs/model_card.md) sums up what the model is for, its results and its limits.

![Calibration curve: predicted risk against the observed share with heart disease](images/calibration_curve.png)

**Results in other hospitals** (external validation, the extra analysis for the 4th member; code in [`src/external_validation.py`](src/external_validation.py), all values in [`models/external_metrics.json`](models/external_metrics.json)). Both models were trained on Cleveland only and applied without retraining, at the same 0.25 threshold. ROC-AUC with its 95% bootstrap interval (1000 draws):

| Centre (patients, of them without disease) | Model | ROC-AUC (95% CI) | Brier | Sensitivity | Specificity | Mean predicted risk / observed rate |
|---|---|---|---|---|---|---|
| Hungary (294, 188) | Risk model | 0.89 (0.84–0.93) | 0.136 | 0.78 | 0.84 | 27% / 36% |
| | Reduced model | 0.88 (0.83–0.92) | 0.131 | 0.91 | 0.61 | 40% / 36% |
| Switzerland (123, 8) | Risk model | 0.77 (0.57–0.93) | 0.256 | 0.84 | 0.38 | 54% / 93% |
| | Reduced model | 0.74 (0.56–0.92) | 0.164 | 0.94 | 0.25 | 66% / 93% |
| VA Long Beach (200, 51) | Risk model | 0.70 (0.61–0.78) | 0.286 | 0.80 | 0.49 | 43% / 74% |
| | Reduced model | 0.74 (0.65–0.81) | 0.176 | 0.97 | 0.16 | 67% / 74% |

The risk model still ranks patients well in Hungary but less well in VA, and in Switzerland the interval is very wide because only 8 patients have no disease. In all three hospitals it **underestimates the risk**, most likely because `ca` and `thal` are missing for most patients there and are filled with the most common Cleveland values, which lower the risk. The reduced model, which does not use these tests, gives a better Brier score in all three hospitals and risks much closer to the observed rates, but at the 0.25 threshold it also flags many patients without disease (specificity 0.16 in VA). Before any use in a new hospital the model would have to be recalibrated, and the threshold chosen again, on local patients. Details: notebook section 7.5.

**Example output** for a fictional patient (card B of the usability test: man, 63, asymptomatic, blood pressure 150 mm Hg, cholesterol 268 mg/dl, maximum heart rate 118 bpm, chest pain during exercise, ST depression 2.6 mm, 2 vessels coloured, reversible thallium defect):

```
Risk of heart disease: 99%   Risk band: high
Raises the risk most:  chest pain type (+0.88), thallium test (+0.65), maximum heart rate (+0.51), sex (+0.50), vessels (+0.44)
```

The numbers in brackets are contributions to the log-odds (notebook section 7.3).

To train the model again and rewrite the files in `models/`:

```bash
python -m src.train --compare --subgroups --save   # about one minute
```

## Running the tests

From the repository root:

```bash
pip install -r requirements.txt
python data/download_data.py      # data is not committed
python -m pytest -v
```

| Test file | What it checks |
|---|---|
| `tests/test_smoke.py` | the shared modules import and agree on the interface |
| `tests/test_validation.py` | input checks: types, ranges, missing and impossible values |
| `tests/test_data_prep.py` | cleaning, train/test split, no leakage, external centres |
| `tests/test_eda.py` | exploration tables and figures |
| `tests/test_plot_style.py` | shared figure style and colours |
| `tests/test_model.py` | metrics, ZeroR, models, cross-validation, calibration, threshold, subgroups |
| `tests/test_external_validation.py` | metrics on Hungary, Switzerland and VA |
| `tests/test_explain.py` | contributions add up to the model's log-odds; global importance |
| `tests/test_usability.py` | SUS score and task table |
| `tests/test_risk.py` | the app's risk and band functions (`app/risk.py`) |
| `tests/test_about_page.py` | the About / Limits page runs and shows every section |
| `tests/test_app.py` | the app page: result for a fictional patient, the message for an impossible value, the old result hidden after a change |
| `tests/test_end_to_end.py` | form values → validation → model → risk, band and explanation |

**CI.** GitHub Actions ([`tests.yml`](.github/workflows/tests.yml)) runs on every pull request to `main`: it installs `requirements.txt` on Python 3.12 and 3.13 (3.13 is what Google Colab uses), downloads the data, runs pytest and, on 3.13, runs `notebooks/project.ipynb` from start to end. `main` is protected: a PR is merged only after one approval and with both checks green.

**Colab.** The *Open in Colab* badge at the top opens the notebook; run the first cell, then *Runtime → Run all*.

## Folder structure

```
├── README.md                  # project overview (part of the report)
├── CONTRIBUTIONS.md           # who did what, and how each part works
├── requirements.txt           # pinned versions (scikit-learn must match the saved model)
├── pytest.ini, conftest.py    # test settings
├── .github/workflows/tests.yml  # runs the tests and the notebook on every pull request
├── notebooks/
│   └── project.ipynb          # Colab notebook (part of the report)
├── data/
│   └── download_data.py       # downloads the four UCI files (data is not committed)
├── src/
│   ├── schema.py              # the 13 inputs: labels, units, ranges, options
│   ├── data_prep.py           # loading, cleaning, target, train/test split, external centres
│   ├── eda.py                 # exploration tables and figures
│   ├── train.py               # model pipelines, training, threshold and risk bands
│   ├── evaluate.py            # metrics and calibration
│   ├── explain.py             # per-patient contributions
│   ├── external_validation.py # tests the saved models on Hungary, Switzerland and VA
│   ├── usability.py           # SUS scores and task results
│   └── plot_style.py          # shared figure style
├── models/                    # saved models (.joblib) and results (.json)
├── app/
│   ├── app.py                 # Streamlit form and result page
│   ├── validation.py          # input checks
│   ├── risk.py                # risk, risk band and explanation for one patient
│   └── pages/about_limits.py  # About / Limits page
├── tests/                     # pytest tests (one file per module)
├── docs/
│   ├── data_note.md           # data note
│   ├── decisions.md           # decision log with dates
│   ├── interfaces.md          # agreed inputs and outputs between parts
│   ├── model_card.md          # model card: intended use, results, limits
│   └── usability/             # usability protocol, scenarios, SUS form, results
└── images/                    # figures saved by the code
```

## Who did what

<!-- Every member writes their own row — 22 Dec. Must match the commit history and the report's Contributions section. -->

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @Damla-Demirbilek | Repository setup, data, data preparation, exploration, external validation (extra analysis) | `data/download_data.py`, `src/schema.py`, `src/data_prep.py`, `src/eda.py`, `src/external_validation.py`, `tests/test_data_prep.py`, `tests/test_eda.py`, `tests/test_external_validation.py`, `models/external_metrics.json`, `docs/data_note.md`, `docs/interfaces.md`, `docs/decisions.md`; notebook §1–§5, §7.5, §11; README overview, data, folder structure |
| @Canertsz | Baseline, models, evaluation, calibration, subgroup results, model card | `src/train.py`, `src/evaluate.py`, `src/plot_style.py`, `tests/test_model.py`, `tests/test_plot_style.py`, `models/`, `docs/model_card.md`; notebook §6, §7.1–7.2, §9–10; README model section |
| @ZeynepSelinBuyruk | Streamlit app, input validation, deployment, limitations | `app/app.py`, `app/validation.py`, `app/risk.py`, `app/pages/about_limits.py`, `tests/test_validation.py`, `tests/test_risk.py`, `tests/test_about_page.py`, `tests/test_app.py`, the live app on Streamlit Community Cloud; notebook §8 and conclusion; README "How to install and run" |
| @hamitiscioglu-cmd | Explainability, usability test protocol and task walkthrough, tests/CI, Colab | `src/explain.py`, `src/usability.py`, `tests/test_explain.py`, `tests/test_usability.py`, `tests/test_end_to_end.py`, `tests/test_smoke.py`, `conftest.py`, `.github/workflows/tests.yml`, `requirements.txt`, `docs/usability/`; notebook setup cell, §7.3–7.4; README tests section |

Every member commits their own work from their own GitHub account. Details per member: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## External code, libraries and AI tools

Versions are pinned in [`requirements.txt`](requirements.txt).

| What | Used for | Where |
|---|---|---|
| pandas, NumPy | Loading, cleaning and summarising the data; calculations | `src/`, `app/risk.py`, notebook |
| scikit-learn 1.6.1 | Model pipelines, ZeroR, cross-validation, comparison models, metrics, permutation importance | `src/train.py`, `src/evaluate.py`, `src/explain.py`, `src/data_prep.py` |
| joblib | Saving and loading the trained models | `models/*.joblib` |
| Matplotlib | All figures | `src/plot_style.py`, `src/eda.py`, `src/evaluate.py`, `src/explain.py`, `src/usability.py` |
| Streamlit, Streamlit Community Cloud | The web app and its hosting | `app/` |
| pytest, nbclient, ipykernel, GitHub Actions | Tests, and running the notebook from start to end on every pull request | `tests/`, `.github/workflows/tests.yml` |
| Google Colab | Running the notebook | `notebooks/project.ipynb` |
| Claude Code (Anthropic), an AI assistant, used by Caner | Helped write the code, tests, figures and texts of Caner's part (model, evaluation, calibration, subgroups, model card, notebook sections 6, 7.1–7.2, 9 and 10, README model section) and his pull request reviews | `src/train.py`, `src/evaluate.py`, `src/plot_style.py`, `tests/test_model.py`, `tests/test_plot_style.py`, `docs/model_card.md`, notebook, README |
| Claude (Anthropic), an AI assistant, used by Damla | Helped write the code, tests and texts of Damla's part (data download, schema, data preparation, exploration, external validation, notebook sections 1–5, 7.5 and 11, README overview, data and folder structure). Results on the real data were checked by running the code in Colab and comparing the numbers with the saved JSON files. No external code was copied; the data is downloaded from UCI | `data/download_data.py`, `src/schema.py`, `src/data_prep.py`, `src/eda.py`, `src/external_validation.py`, their tests, `docs/data_note.md`, notebook, README |
| Claude (Anthropic), an AI assistant, used by Zeynep Selin | Helped write the code, tests and texts of Zeynep Selin's part (Streamlit app, input validation, risk and explanation display, About / Limits page, notebook section 8 and conclusion, README "How to install and run") and helped with the deployment and the pull request reviews. The changes went through pull requests with the automated tests and a teammate's review before merging | `app/app.py`, `app/validation.py`, `app/risk.py`, `app/pages/about_limits.py`, their tests, notebook, README |
| AI tools and external code used by Hamit | *To be filled in by Hamit* | |

## Report

There is no separate report file: this README is the report (course announcement). The notebook [`notebooks/project.ipynb`](notebooks/project.ipynb) has the full analysis with all code and figures, and the [model card](docs/model_card.md) sums up the model, its results and its limits.

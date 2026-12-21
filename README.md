# SE309-25 · Interactive Clinical Risk Calculator

[![tests](https://github.com/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/actions/workflows/tests.yml/badge.svg)](https://github.com/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Damla-Demirbilek/SE309-Interactive-Clinical-Risk-Calculator/blob/main/notebooks/project.ipynb)

**Course:** SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27
**Topic code:** SE309-25   ·   **Working as:** Group (4 members)  
**Extension (groups of 3+):** usability test with five users · model card  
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

<!-- Zeynep Selin — 22 Dec: Open in Colab badge + step-by-step (Colab and Streamlit) -->

## Presentation video

<!-- Zeynep Selin — 24 Dec: video link (timestamps in video.md) -->

## What the project does

We build a calibrated, explainable model that estimates heart-disease risk from the public UCI Heart Disease (Cleveland) data and connect it to a Streamlit app. The user fills in a form; the app validates the inputs and shows the risk as a percentage, a risk band (low / medium / high) and the variables that raise or lower the risk. Every result carries an "educational use only" warning.

<!-- Damla — 20 Dec: final version -->

## Data

| Dataset | Source | Use | Licence |
|---|---|---|---|
| UCI Heart Disease — Cleveland | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | Training and test | CC BY 4.0 |
| UCI Heart Disease — Hungary, Switzerland, VA Long Beach | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | External validation (extra analysis) | CC BY 4.0 |

> Only public data is used. No real patient records, and no identifiable health data is uploaded to online tools (AI chatbots included). Data files are not stored in this repository; `data/download_data.py` downloads them.

<!-- Damla — 20 Dec: sizes, data note summary -->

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

The test set is small, so we take the cross-validation values as the more careful estimate. The model misses women with heart disease more often than men (sensitivity 0.75 vs 0.94, only 16 women with disease) and gives more false alarms from age 55. In other hospitals it works less well: see the external validation in the notebook, section 7.5.

![Calibration curve: predicted risk against the observed share with heart disease](images/calibration_curve.png)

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

<!-- Hamit — 22 Dec: final version -->

From the repository root:

```bash
pip install -r requirements.txt
python data/download_data.py      # data is not committed
python -m pytest -v
```

GitHub Actions runs the same tests on every pull request to `main` (`.github/workflows/tests.yml`); a PR is merged only when the **tests** check is green.

## Folder structure

```
├── README.md
├── CONTRIBUTIONS.md # who did what, per member
├── requirements.txt
├── data/            # download_data.py (data files are not committed)
├── src/             # schema, data preparation, training, evaluation, explanation
├── models/          # saved model and metrics
├── app/             # Streamlit app and input validation
├── tests/           # pytest tests
├── notebooks/       # project.ipynb (Colab)
├── docs/            # decision log, model card, usability test, report sections
├── images/          # figures used in the report and README
└── reports/         # final_report.pdf
```

<!-- Damla — 20 Dec: final version -->

## Who did what

<!-- Every member writes their own row — 22 Dec. Must match the commit history and the report's Contributions section. -->

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @Damla-Demirbilek | Repository setup, data, data preparation, external validation (extra analysis) | |
| @Canertsz | Baseline, models, evaluation, calibration, model card | |
| @ZeynepSelinBuyruk | Streamlit app, input validation, deployment, limitations | |
| @hamitiscioglu-cmd | Explainability, usability test, tests/CI, Colab | |

Every member commits their own work from their own GitHub account. Details per member: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## External code, libraries and AI tools

<!-- Everyone — 22 Dec; Caner collects -->

| What | Used for | Where |
|---|---|---|
| | | |

## Report

- Final report: [`reports/final_report.pdf`](reports/final_report.pdf) <!-- added 24 Dec -->

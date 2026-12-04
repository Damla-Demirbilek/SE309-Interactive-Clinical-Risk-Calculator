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

<!-- Caner — 20 Dec -->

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

# Model card: heart disease risk model

Final version (23 Dec 2026), following Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019, [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).

> ⚠️ **For education only.** Not a diagnostic or treatment tool. Do not use it for decisions about a real person.

## 1. Model details

| | |
|---|---|
| Developed by | SE309-25 group: Damla Demirbilek (data), Caner Tüysüz (model), Zeynep Selin Buyruk (app), Hamit İşcioğlu (explanation, usability) |
| Version | First version, December 2026 |
| Type | Logistic regression (`C = 0.3`) in one scikit-learn 1.6.1 pipeline with imputation, scaling and one-hot encoding |
| Input | 13 values of one patient, raw units, missing values allowed ([`src/schema.py`](../src/schema.py)) |
| Output | Risk of heart disease between 0 and 1, shown as a percentage and a band: low < 25% ≤ medium < 75% ≤ high |
| Files | `models/risk_model.joblib` (used by the app), `models/risk_model_reduced.joblib` (without `ca`, `thal`, `slope`; external validation only) |
| Code | [`src/train.py`](../src/train.py), [`src/evaluate.py`](../src/evaluate.py); decisions in [`docs/decisions.md`](decisions.md) |

## 2. Intended use

- **Meant for:** teaching and discussing how clinical risk models work: what a calibrated risk is, how a threshold changes the errors, how a model behaves in other hospitals.
- **Users:** students, teachers and others learning about risk models.
- **Not meant for:** diagnosis, treatment, triage or screening; replacing a doctor's judgement; people without symptoms; people like those who are not in the data (section 8).

## 3. Factors

Results are reported separately for women and men, for patients under 55 and from 55, and for four hospitals (Cleveland, Hungary, Switzerland, VA Long Beach). Ethnicity and income are not in the data, so we could not check them.

## 4. Metrics

- **Ranking:** ROC-AUC. **Quality of the percentage:** Brier score and calibration.
- **Errors at the threshold of 0.25:** sensitivity and specificity. A missed patient counts as 3 times as harmful as an unnecessary further test, which gives 1 / (1 + 3) = 0.25. The factor 3 is our judgement, not a medical standard.
- **Uncertainty:** 95% bootstrap intervals. Accuracy is only shown next to the ZeroR baseline, because it hides missed patients.

## 5. Training data

UCI Heart Disease, Cleveland Clinic ([source](https://archive.ics.uci.edu/dataset/45/heart+disease), CC BY 4.0): 303 adults referred for coronary angiography in the 1980s, 46% with heart disease, 32% women. The label is more than 50% narrowing of a major coronary vessel on the angiogram. A stratified split gives 227 training and 76 test patients. Full description: [`docs/data_note.md`](data_note.md).

## 6. Evaluation data

- **Test set:** 76 Cleveland patients. No model or setting was chosen with them, but they were scored more than once during development (`docs/decisions.md`).
- **Cross-validation:** out-of-fold risks of the 227 training patients; the more careful estimate, and the only one large enough for subgroups.
- **External validation:** 617 patients from Hungary (294), Switzerland (123) and VA Long Beach (200), never used for training.

## 7. Results

**Cleveland** (threshold 0.25; `models/metrics.json`, `models/subgroup_metrics.json`)

| | ROC-AUC | Brier | Sensitivity | Specificity |
|---|---|---|---|---|
| Test set (76) | 0.95 | 0.093 | 0.94 | 0.63 |
| Cross-validation (227) | 0.90 (0.86–0.94) | 0.124 | 0.91 (0.86–0.96) | 0.64 (0.55–0.73) |
| ZeroR baseline, test set | 0.50 | 0.248 | 0.00 | 1.00 |

**Calibration** (cross-validation): mean predicted risk 46.2%, observed 45.8%, slope 1.09. Share with heart disease per band: low 10%, medium 47%, high 94%.

**Subgroups** (cross-validation, 95% intervals)

| Group | Patients | With disease | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Women | 71 | 16 | 0.88 (0.78–0.96) | **0.75 (0.50–0.94)** | 0.75 (0.63–0.85) |
| Men | 156 | 88 | 0.89 (0.83–0.94) | 0.94 (0.89–0.99) | 0.56 (0.44–0.68) |
| Age < 55 | 109 | 34 | 0.92 (0.86–0.97) | 0.94 (0.85–1.00) | 0.77 (0.67–0.86) |
| Age ≥ 55 | 118 | 70 | 0.85 (0.78–0.92) | 0.90 (0.83–0.97) | **0.44 (0.30–0.59)** |

**Other hospitals**, without retraining, at the same threshold of 0.25 (`models/external_metrics.json`, 95% intervals)

| Centre | Model | ROC-AUC | Brier | Sensitivity | Specificity | Mean predicted risk | Observed |
|---|---|---|---|---|---|---|---|
| Hungary (294) | full | 0.89 (0.84–0.93) | 0.136 | 0.78 (0.70–0.86) | 0.84 (0.79–0.89) | 27% | 36% |
|  | reduced | 0.88 (0.83–0.92) | 0.131 | 0.91 (0.85–0.96) | 0.61 (0.55–0.68) | 40% | 36% |
| Switzerland (123, only 8 without disease) | full | 0.77 (0.57–0.93) | 0.256 | 0.84 (0.78–0.91) | 0.38 (0.00–0.78) | 54% | 93% |
|  | reduced | 0.74 (0.56–0.92) | 0.164 | 0.94 (0.89–0.98) | 0.25 (0.00–0.64) | 66% | 93% |
| VA Long Beach (200) | full | 0.70 (0.61–0.78) | 0.286 | 0.80 (0.73–0.86) | 0.49 (0.35–0.63) | 43% | 74% |
|  | reduced | 0.74 (0.65–0.81) | 0.176 | 0.97 (0.95–0.99) | 0.16 (0.06–0.26) | 67% | 74% |

The model used in the app underestimates the risk in all three hospitals. `ca` and `thal` are missing for most patients there and are filled with the most common Cleveland value, which lowers the risk. The reduced model has a similar ROC-AUC but a better Brier score in every centre.

At the threshold of 0.25 the full model finds 78–84% of the patients with disease in the other hospitals (94% on the Cleveland test set). The reduced model finds more of them (91–97%), but flags many more patients without disease by mistake: in VA only 16% of them are cleared. In Hungary the reduced model's risks are slightly too high (40% vs 36%). The Swiss specificity rests on 8 patients and says almost nothing.

**What drives the model:** `ca`, chest pain type (`cp`) and `thal` are the three most important variables in both methods we used (mean contribution and permutation importance, Spearman 0.87; notebook section 7.3). `ca` and `thal` are also the ones most often missing in the other hospitals.

## 8. Limits

- **Old, small and selected data.** 303 patients from one hospital in the 1980s, all already referred for angiography. In the general population the real risk is much lower than what the model shows.
- **Who is not covered:** people without symptoms, anyone younger than 29 or older than 77 (the ages in Cleveland), and patients of other hospitals, where the shown risk was too low.
- **Women** with heart disease are missed more often than men (sensitivity 0.75 vs 0.94). With only 16 women with disease the size of the gap is uncertain.
- **Low risk is not "no risk":** about 1 in 10 patients in the low band had heart disease.
- **Hard-to-get inputs:** `ca` (fluoroscopy) and `thal` (thallium scan) are not available at a first visit. If they are left empty the model assumes the most common value, which makes the risk look lower.
- **Exercise test needed:** maximum heart rate, exercise-induced angina, ST depression and ST slope come from an exercise test, so the model fits patients who cannot do one poorly.
- **Not causes:** the explanation shows how the model uses each value, not what causes heart disease.

## 9. Ethical considerations

- **Harm from a wrong result:** a risk that is too low can falsely reassure someone; one that is too high can cause worry and unnecessary tests. This is why every result carries a warning and the app is for education only.
- **Fairness:** the difference between women and men is reported here instead of hidden in an average.
- **Privacy:** the public data have no names or other direct identifiers. The documentation does not say whether the patients agreed to research use. The app does not store what users type in.

## 10. Recommendations

Before any use with real patients the model would need: new and larger data with enough women, recalibration and a new threshold for each hospital, a harm ratio agreed with doctors, and a clinical study with ethical approval.

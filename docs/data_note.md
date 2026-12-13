# Data note

Final version (Dec 13), after data preparation (`src/data_prep.py`) and exploration (notebook section 4, `src/eda.py`). The numbers below were counted from the downloaded files; `tests/test_data_prep.py` and `tests/test_eda.py` check them in CI.

## Source and licence

| | |
|---|---|
| Dataset | UCI Heart Disease (Cleveland, Hungary, Switzerland, VA Long Beach) |
| Link | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Creators | Andras Janosi (Hungarian Institute of Cardiology, Budapest), William Steinbrunn (University Hospital Zurich), Matthias Pfisterer (University Hospital Basel), Robert Detrano (V.A. Medical Center Long Beach and Cleveland Clinic Foundation) |
| Donated to UCI | 30 June 1988 |
| Licence | CC BY 4.0 (free to use and adapt with credit) |
| Citation | Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X |
| Original study | Detrano, R. et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310. https://doi.org/10.1016/0002-9149(89)90524-9 |
| How we use it | Cleveland (303 patients): training and test. Hungary, Switzerland, VA: external validation only. |

We use the "processed" files with 14 of the original 76 attributes, the same subset used in published work.

## 1. Who collected the data?

Cardiologists at four hospitals: the Cleveland Clinic (USA), the Hungarian Institute of Cardiology (Budapest), the university hospitals of Zurich and Basel (Switzerland) and the V.A. Medical Center in Long Beach (USA). Each centre recorded its own patients; the data were brought together by Robert Detrano's group.

## 2. Why?

To build and test a probability model for coronary artery disease from routine clinical and non-invasive test results, and to see whether a model made in one hospital still works in hospitals in other countries (Detrano et al., 1989). This is close to our own question, which is why we keep the three other centres for external validation.

## 3. When, where and on whom — and who could never be in the data?

The patients were adults with chest pain or suspected coronary disease who were **referred for coronary angiography** at the four centres in the 1980s (the study was published in 1989 and the data donated in 1988). They are not a general population sample: everyone already had a reason to be checked for heart disease.

People who **could never be in the data**: anyone who was not referred for angiography (no symptoms, never seen by a cardiologist, or judged too low or too high risk to need it), children and young adults (the youngest patient is 28), people older than 77, and patients from outside these four hospitals in the USA, Hungary and Switzerland. Women are present but few (97 in Cleveland, 6 in VA), and patients who could not do an exercise test are mostly missing those values (about a quarter of VA). The calculator therefore says nothing reliable about these groups.

| Centre | Patients | Disease (`num > 0`) | Women | Age | Main missing values (`?`) | Impossible values |
|---|---|---|---|---|---|---|
| Cleveland | 303 | 46% | 97 (32%) | 29–77 | `ca` 4, `thal` 2 | none |
| Hungary | 294 | 36% | 81 (28%) | 28–66 | `ca` 291, `thal` 266, `slope` 190, `chol` 23, `fbs` 8 | none |
| Switzerland | 123 | 93% | 10 (8%) | 32–74 | `ca` 118, `fbs` 75, `thal` 52, `slope` 17, `oldpeak` 6 | `chol` = 0 for all 123 |
| VA Long Beach | 200 | 74% | 6 (3%) | 35–77 | `ca` 198, `thal` 166, `slope` 102, `trestbps` 56, `oldpeak` 56, `thalach` 53, `exang` 53 | `chol` = 0 for 49, `trestbps` = 0 for 1 |

Counted from the downloaded files (`python -m src.eda`). Negative `oldpeak` (ST elevation, a real value): Switzerland 11, VA 1, others 0.

The centres are very different: disease is found in 36% of the Hungarian patients but 93% of the Swiss ones, and Switzerland and VA are almost all men. Hungary and VA each contain one row that is repeated exactly; we keep both copies (see `docs/decisions.md`, Dec 13). A model trained on Cleveland will meet a different mix of patients in each centre, which is exactly what the external validation is meant to show.

## 4. What exactly is the label, and who decided it?

`num` is the angiography result: 0 means less than 50% narrowing of the diameter in every major coronary vessel, 1–4 means more than 50% narrowing (the values 1–4 are not explained consistently in the documentation). The label was decided by the cardiologists of each centre from the coronary angiogram. Most of the 13 inputs come from other examinations and tests, but `ca` (vessels coloured by fluoroscopy) comes from imaging that is closely related to angiography, so it is not fully separate from the label (see section 7). Like most work on this data we predict **disease yes/no**: `target = 1` if `num > 0`. Angiography is the reference test, so the label is reliable, but it describes narrowed vessels on one day, not a future heart attack.

## 5. What is missing, how much, and by which mechanism?

Missing values are written as `?`. In Cleveland only `ca` and `thal` are missing (4 patients without `ca`, 2 without `thal`, 6 values in total). In the other centres whole tests are missing for most patients (see table above), e.g. `ca` for 291 of 294 Hungarian and 198 of 200 VA patients: `ca` (fluoroscopy) and `thal` (thallium scan) were often simply not done there, and `slope` is often missing too. Share missing after cleaning (variables with any missing value):

| Variable | Cleveland | Hungary | Switzerland | VA Long Beach |
|---|---|---|---|---|
| `trestbps` | 0% | 0.3% | 1.6% | 28.5% |
| `chol` | 0% | 7.8% | 100% | 28.0% |
| `fbs` | 0% | 2.7% | 61.0% | 3.5% |
| `restecg` | 0% | 0.3% | 0.8% | 0% |
| `thalach` | 0% | 0.3% | 0.8% | 26.5% |
| `exang` | 0% | 0.3% | 0.8% | 26.5% |
| `oldpeak` | 0% | 0% | 4.9% | 28.0% |
| `slope` | 0% | 64.6% | 13.8% | 51.0% |
| `ca` | 1.3% | 99.0% | 95.9% | 99.0% |
| `thal` | 0.7% | 90.5% | 42.3% | 83.0% |

**Mechanism.**
- *Cleveland* (6 values in `ca` and `thal`): too few to see a pattern; we treat them as missing completely at random (**MCAR**). They are filled with the training median / most frequent value inside the model pipeline.
- *Other centres*: missingness depends on the centre, which we observe, so it is at least missing at random given the centre (**MAR**): some hospitals did not do fluoroscopy or a thallium scan routinely. It is probably also partly **MNAR**: a test may be skipped because the doctor already judged it unnecessary, or because the patient could not exercise, and both are linked to how ill the patient is, which we do not see.

Filling these values in cannot recreate them and can hide real differences between centres. This is why Caner also trains a reduced model without `ca`, `thal` and `slope`, and why external validation is reported for both models.

## 6. Which values are impossible?

Some values cannot be real measurements and are clearly missing data in disguise: cholesterol = 0 (all 123 Swiss patients and 49 VA patients) and resting blood pressure = 0 (1 VA patient). For Switzerland this means cholesterol is in fact missing for everyone. `data_prep.py` turns values outside `possible_min`/`possible_max` in `src/schema.py` into missing values. Unusual but possible values (e.g. cholesterol above 600, negative `oldpeak` = ST elevation) are kept. No value in Cleveland is impossible or outside the form range; the highest cholesterol (564 mg/dl) is unusual but possible. See `docs/decisions.md` (Dec 4).

## 7. When does each column become available? (leakage)

All 13 inputs come from history, examination, ECG, exercise test, thallium scan and fluoroscopy, recorded before or around the angiography, and none of them is the angiography result itself. Two points still need care:

- `ca` (vessels coloured by fluoroscopy) and `thal` (thallium scan) are close to the outcome and are not available in a normal first visit. A model that leans on them looks better than it would be in practice. The reduced model shows how much they add.
- The train/test split is done once, stratified and with a fixed seed; imputation and scaling are learned on the training part only, inside the model pipeline, so nothing from the test set or the external centres leaks into training.

## 8. Who consented, and to what?

The UCI page states that patient names and social security numbers were removed and replaced with dummy values; the 14 attributes we use contain no direct identifiers. The patients presumably agreed to the examinations and to angiography as part of their care. The documentation does not say whether, or how, they consented to their data being used for research or shared publicly; the data were collected for a published clinical study in the 1980s and later released by the investigators. We cannot check this, so we treat the data with care. We use only this public, de-identified data, do not try to link it to anyone, and do not upload it to online AI tools.

## What this means for the calculator

- It estimates the risk for **adults referred for angiography**, not for screening healthy people; in a general population the real risk is much lower than the 46% seen in Cleveland.
- The data are about 40 years old and mostly from men (68% in Cleveland, over 90% in Switzerland and VA), so results for women are less certain. This goes on the app's About / Limits page.
- The exercise and imaging results (`thalach`, `oldpeak`, `exang`, `cp`, `thal`, `ca`) separate the classes best (notebook section 4), but `ca` and `thal` are often unavailable outside Cleveland and in a first visit; results with and without them are shown side by side.

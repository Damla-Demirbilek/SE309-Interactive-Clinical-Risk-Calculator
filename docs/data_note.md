# Data note

Draft (Dec 7). Final version on Dec 14, after data preparation and EDA.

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

## 3. When and where, and on whom?

The patients were adults with chest pain or suspected coronary disease who were **referred for coronary angiography** at the four centres in the 1980s (the study was published in 1989 and the data donated in 1988). They are not a general population sample: everyone already had a reason to be checked for heart disease.

| Centre | Patients | Disease (`num > 0`) | Women | Age | Main missing values (`?`) | Impossible values |
|---|---|---|---|---|---|---|
| Cleveland | 303 | 46% | 97 (32%) | 29–77 | `ca` 4, `thal` 2 | none |
| Hungary | 294 | 36% | 81 (28%) | 28–66 | `ca` 291, `thal` 266, `slope` 190, `chol` 23, `fbs` 8 | none |
| Switzerland | 123 | 93% | 10 (8%) | 32–74 | `ca` 118, `fbs` 75, `thal` 52, `slope` 17, `oldpeak` 6 | `chol` = 0 for all 123 |
| VA Long Beach | 200 | 74% | 6 (3%) | 35–77 | `ca` 198, `thal` 166, `slope` 102, `trestbps` 56, `oldpeak` 56, `thalach` 53, `exang` 53 | `chol` = 0 for 49, `trestbps` = 0 for 1 |

Counted on Dec 7 from the downloaded files. Negative `oldpeak` (ST elevation, a real value): Switzerland 11, VA 1, others 0.

The centres are very different: disease is found in 36% of the Hungarian patients but 93% of the Swiss ones, and Switzerland and VA are almost all men. A model trained on Cleveland will meet a different mix of patients in each centre, which is exactly what the external validation is meant to show.

## 4. What does the label mean?

`num` is the angiography result: 0 means less than 50% narrowing of the diameter in every major coronary vessel, 1–4 means more than 50% narrowing (the values 1–4 are not explained consistently in the documentation). Like most work on this data we predict **disease yes/no**: `target = 1` if `num > 0`. Angiography is the reference test, so the label is reliable, but it describes narrowed vessels on one day, not a future heart attack.

## 5. Missing values: how and why?

Missing values are written as `?`. In Cleveland only `ca` and `thal` are missing (4 patients without `ca`, 2 without `thal`, 6 values in total). In the other centres whole tests are missing for most patients (see table above), e.g. `ca` for 291 of 294 Hungarian and 198 of 200 VA patients: `ca` (fluoroscopy) and `thal` (thallium scan) were often simply not done there, and `slope` is often missing too. This is **not random**: it depends on the hospital and on which tests the patient had, so filling these values in can hide real differences between centres. This is why Caner also trains a reduced model without `ca`, `thal` and `slope`.

## 6. Impossible values

Some values cannot be real measurements and are clearly missing data in disguise: cholesterol = 0 (all 123 Swiss patients and 49 VA patients) and resting blood pressure = 0 (1 VA patient). For Switzerland this means cholesterol is in fact missing for everyone. `data_prep.py` turns values outside `possible_min`/`possible_max` in `src/schema.py` into missing values. Unusual but possible values (e.g. cholesterol above 600, negative `oldpeak` = ST elevation) are kept. See `docs/decisions.md` (Dec 4).

## 7. Timing and leakage risk

All 13 inputs come from history, examination, ECG, exercise test, thallium scan and fluoroscopy, recorded before or around the angiography, and none of them is the angiography result itself. Two points still need care:

- `ca` (vessels coloured by fluoroscopy) and `thal` (thallium scan) are close to the outcome and are not available in a normal first visit. A model that leans on them looks better than it would be in practice. The reduced model shows how much they add.
- The train/test split is done once, stratified and with a fixed seed; imputation and scaling are learned on the training part only, inside the model pipeline, so nothing from the test set or the external centres leaks into training.

## 8. Consent and privacy

The UCI page states that patient names and social security numbers were removed and replaced with dummy values; the 14 attributes we use contain no direct identifiers. The documentation does not say how consent was obtained; the data were collected for a published clinical study and released for research. We use only this public, de-identified data, do not try to link it to anyone, and do not upload it to online AI tools.

## What this means for the calculator

- It estimates the risk for **adults referred for angiography**, not for screening healthy people; in a general population the real risk is much lower than the 46% seen in Cleveland.
- The data are about 40 years old and mostly from men (68% in Cleveland, over 90% in Switzerland and VA), so results for women are less certain. This goes on the app's About / Limits page.

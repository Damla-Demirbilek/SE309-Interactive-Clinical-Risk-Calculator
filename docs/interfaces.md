# Interfaces

What each part takes and gives, so everyone can work without waiting for the others.

**How we agree on this:** Damla wrote this first version so everyone can start from the same reference. The owner of each section is named in its heading; each owner checks their own section in the PR and approves it or leaves a comment. If an interface has to change later, write in the group first and update this file in the same PR as the change.

**Draft first, real version later:** every owner puts a simple draft of their output in the repo early. Others build on the draft; when the real version arrives only the content changes, not the names or the format.

## Shared settings

| Setting | Value |
|---|---|
| Feature names | UCI names: `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal` |
| Target | `target` = 1 if `num > 0` (heart disease), else 0 |
| Train/test split | stratified, `test_size=0.25` (as in the course notebook template), `random_state=42` |
| Random seed everywhere | `42` |
| Raw data | `data/heart_cleveland.csv`, `data/external/heart_{hungary,switzerland,va}.csv` (from `data/download_data.py`, not committed) |

## 1. `src/schema.py` — Damla → Zeynep Selin, Caner

```python
FEATURES = {
    "trestbps": {
        "label": "Resting blood pressure",
        "type": "numeric",          # "numeric" or "categorical"
        "unit": "mm Hg",
        "min": 80, "max": 220,      # numeric only: range the form and validation accept
        "possible_min": 40, "possible_max": 300,   # outside this = not a real value, NaN in data_prep
    },
    "cp": {
        "label": "Chest pain type",
        "type": "categorical",
        "unit": None,
        "options": {1: "Typical angina", 2: "Atypical angina",
                    3: "Non-anginal pain", 4: "Asymptomatic"},
    },
    # ... all 13 features
}
FEATURE_NAMES = list(FEATURES)       # model column order
NUMERIC_FEATURES = [...]
CATEGORICAL_FEATURES = [...]
TARGET = "target"
```

Draft: Dec 3 (names, types, rough ranges) · Real: Dec 4 (ranges checked with Zeynep Selin)

`min`/`max` and `possible_min`/`possible_max` are kept apart on purpose: the form can be strict, while unusual but real values in the data (e.g. cholesterol 603 in Hungary, negative `oldpeak` in Switzerland and VA) are not thrown away.

## 2. `src/data_prep.py` — Damla → Caner

```python
X_train, X_test, y_train, y_test = load_clean()
```

- `X_*`: pandas DataFrame with the columns in `FEATURE_NAMES`, **raw units** (no scaling, no one-hot encoding). Missing values stay as `NaN`.
- `y_*`: pandas Series of 0/1, named `target`.
- Cleaning done here: `"?"` → `NaN`, values outside `possible_min`/`possible_max` (e.g. `chol = 0`, `trestbps = 0`) and unknown category codes → `NaN`, target made binary, stratified split.
- **Not** done here: imputation, scaling, encoding. These are learned from training data only, so they go inside the model pipeline (see 3). This keeps the test set and the external centres free of leakage, and lets the app pass form values to the model as they are.

```python
X_ext, y_ext = load_external("hungary")   # also "switzerland", "va"; same cleaning, no split
```

Draft: Dec 4 · Real: Dec 9 · External: Dec 15

## 3. `models/risk_model.joblib` — Caner → Hamit, Zeynep Selin, Damla

- A fitted scikit-learn `Pipeline`: imputation + scaling/encoding + classifier (calibrated from Dec 15).
- Input: DataFrame with the columns in `FEATURE_NAMES`, raw units, `NaN` allowed.
- `model.predict_proba(X)[:, 1]` = risk of heart disease, between 0 and 1.
- The reduced model (without `ca`, `thal`, `slope`) is saved as `models/risk_model_reduced.joblib` with the same interface.

Draft: Dec 4 (quick logistic regression) · Real: Dec 11 · Calibrated: Dec 15

## 4. `models/metrics.json` — Caner → Zeynep Selin, Damla

```json
{
  "model": "logistic_regression",
  "threshold": 0.5,
  "roc_auc": 0.0,
  "pr_auc": 0.0,
  "brier": 0.0,
  "sensitivity": 0.0,
  "specificity": 0.0,
  "ppv": 0.0,
  "npv": 0.0,
  "n_test": 0
}
```

Draft: Dec 4 (same keys, placeholder values) · Real: Dec 11 · Final: Dec 20

## 5. `app/validation.py` — Zeynep Selin → Hamit

```python
is_valid, errors = validate(patient)
```

- `patient`: dict with the keys in `FEATURE_NAMES`, e.g. `{"age": 54, "sex": 1, "cp": 4, ...}`.
- `is_valid`: bool. `errors`: list of short messages in English for the user, e.g. `"Cholesterol must be between 100 and 600 mg/dl."` Empty list when valid.
- Ranges and options come from `schema.py`, not written again in the app.

Draft: Dec 3 (type checks) · Real: Dec 10

## 6. `src/explain.py` — Hamit → Zeynep Selin

```python
contributions = explain(model, patient)
```

- `patient`: one-row DataFrame with the columns in `FEATURE_NAMES`.
- Returns a dict `{feature_name: contribution}` sorted by absolute size, largest first.
- Positive = raises the risk, negative = lowers it. The app shows the top 5.

Draft: Dec 5 (with a toy model) · Real: Dec 13 · Chart format agreed by Hamit + Zeynep Selin: Dec 7

## 7. `models/external_metrics.json` — Damla → Zeynep Selin, Caner

Exactly the same metric keys as `metrics.json` (`METRIC_KEYS` in `src/evaluate.py`), one block per model and centre; `n_test` is the number of patients in that centre. Written by `src/external_validation.py`; the models are never retrained on these centres.

```json
{
  "full": {
    "hungary":     {"threshold": 0.5, "roc_auc": 0.0, "pr_auc": 0.0, "brier": 0.0, "sensitivity": 0.0,
                    "specificity": 0.0, "ppv": 0.0, "npv": 0.0, "accuracy": 0.0, "n_test": 294},
    "switzerland": {"...": "..."},
    "va":          {"...": "..."}
  },
  "reduced": {"hungary": {"...": "..."}, "switzerland": {"...": "..."}, "va": {"...": "..."}},
  "note": "..."
}
```

A metric that cannot be computed is `null` (same rule as `metrics.json`). Confidence intervals and calibration are added next to these keys on Dec 17.

Draft: Dec 15 (same keys, values `null`) · Real: Dec 17

## 8. `src/plot_style.py` — Caner → everyone

`apply_style()` sets the shared colours and fonts so every figure in the report looks the same. Real: Dec 7

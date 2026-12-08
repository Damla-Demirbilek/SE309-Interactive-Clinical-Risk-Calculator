# Decision log

Add one row on the day a decision is made. Newest at the bottom.

| Date | Decision | Why | Who |
|---|---|---|---|
| 2026-12-02 | Only "Create a merge commit" is allowed for PRs (squash and rebase disabled) | Keeps every member's commits and commit days visible in the history | Damla |
| 2026-12-02 | Data files are not committed; `data/download_data.py` downloads them | Public UCI data is re-downloadable, and committed data would inflate one member's line count | Damla |
| 2026-12-03 | ZeroR baseline = `DummyClassifier(strategy="prior")` | Predicts the majority class like `"most_frequent"`, but gives the training class shares as probabilities (as Weka's ZeroR does), so its Brier score and ROC-AUC are a fair reference | Caner |
| 2026-12-03 | Report sensitivity, specificity, PPV, NPV, ROC-AUC, PR-AUC (average precision) and Brier; accuracy only next to ZeroR | On Cleveland ZeroR reaches 54% accuracy while finding no patient with heart disease (sensitivity 0); the risk is shown as a %, so Brier is needed | Caner |
| 2026-12-03 | Threshold 0.5 for the label-based metrics until the threshold is chosen (16 Dec) | A common starting point; the final threshold will be justified by the cost of a false negative | Caner |
| 2026-12-03 | A metric that cannot be computed is NaN in Python and `null` in JSON | E.g. PPV when the model never predicts disease; a fake 0 would be misleading and NaN is not valid JSON | Caner |
| 2026-12-04 | Imputation, scaling and encoding happen inside the model pipeline, not in `data_prep.py` | They are learned from the training data only (no leakage), and the app and the external centres can pass raw values to the same saved model | Damla, Caner |
| 2026-12-04 | Two ranges per numeric variable: form range (`min`/`max`) and possible range (`possible_min`/`possible_max`) | The form can be strict while unusual but real values in the data are kept; only values that cannot be real (e.g. `chol = 0`) become missing | Damla, Caner |
| 2026-12-04 | `oldpeak` lower limit is -3 (form) / -5 (possible) instead of 0 | Negative values mean ST elevation; 12 patients in Switzerland and VA have them and would otherwise be lost in external validation | Damla, Caner |
| 2026-12-04 | Python 3.12 and pinned library versions in `requirements.txt` (numpy 2.0.2, pandas 2.2.2, scikit-learn 1.6.1, matplotlib 3.10.0) | Same versions as the Google Colab runtime, so Colab, CI and laptops give the same results and the setup cell needs no runtime restart | Hamit |
| 2026-12-07 | Draft model = logistic regression with default settings (C = 1); numeric: median imputation + standard scaling; categorical: most-frequent imputation + one-hot (unknown codes ignored) | Quick first model so the app, explanations and external validation can start; standardised inputs make the coefficients comparable for `explain.py`. Settings are chosen with 5-fold CV on 9–10 Dec | Caner |
| 2026-12-07 | `metrics.json` also holds `accuracy`, a `zero_r` block, `risk_bands` (placeholder 0.2 / 0.5 until 16 Dec) and `sklearn_version` | Additive to the agreed keys (interfaces.md, section 4); the app reads the bands from one place; `risk_model.joblib` only loads with the scikit-learn version it was saved with | Caner |
| 2026-12-07 | Model comparison and settings use 5-fold stratified CV on the training set only (`shuffle=True`, seed 42); the test set is scored once at the end | 227 training patients are too few for a separate validation set; stratified folds keep the 46% disease share in every fold. First result: logistic regression ROC-AUC 0.901 ± 0.042 in CV vs 0.944 on the test set, so the small test set alone looks optimistic | Caner |
| 2026-12-07 | CV keeps the out-of-fold risk of every training patient | Calibration and subgroup results (e.g. ~20 women in the test set) need more patients than the test set has | Caner |

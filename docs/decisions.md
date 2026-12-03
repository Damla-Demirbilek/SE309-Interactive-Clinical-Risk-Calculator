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

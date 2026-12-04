# Decision log

Add one row on the day a decision is made. Newest at the bottom.

| Date | Decision | Why | Who |
|---|---|---|---|
| 2026-12-02 | Only "Create a merge commit" is allowed for PRs (squash and rebase disabled) | Keeps every member's commits and commit days visible in the history | Damla |
| 2026-12-02 | Data files are not committed; `data/download_data.py` downloads them | Public UCI data is re-downloadable, and committed data would inflate one member's line count | Damla |
| 2026-12-04 | Python 3.12 and pinned library versions in `requirements.txt` (numpy 2.0.2, pandas 2.2.2, scikit-learn 1.6.1, matplotlib 3.10.0) | Same versions as the Google Colab runtime, so Colab, CI and laptops give the same results and the setup cell needs no runtime restart | Hamit |

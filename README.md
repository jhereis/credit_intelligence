# Credit Intelligence — Phase 1

Educational credit risk research prototype. No production decisions, real-world approvals or regulatory compliance claims.

## Setup (macOS, Python 3.11 recommended)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Download `application_train.csv` from the Home Credit Default Risk competition (https://www.kaggle.com/competitions/home-credit-default-risk/data), accept its rules and place the extracted CSV in `data/raw/`. Check the competition's restrictions before sharing code derived from the data, trained models, or data publicly. No source data is distributed here. The tests use synthetic data only.

```bash
python -m src.train
```

Outputs: `artifacts/metrics.json` and `artifacts/baseline.joblib` (load only trusted joblib files). The output reports ROC-AUC, Gini, KS, average precision, Brier score, illustrative approval scenarios and descriptive subgroup metrics. Preprocessing fits on the training split only. The random stratified 70/15/15 split is reproducible, not temporal validation. Gender and age are used only for descriptive auditing, not as model inputs; proxy bias is still possible. The target is specific to this dataset and is not a validated 12-month PD. The 10% cutoff is a hypothetical policy, not a real credit decision. No results from the real dataset are included. For the next phase, use the same split for model comparisons and reserve the test set for final assessment; tune on validation only.

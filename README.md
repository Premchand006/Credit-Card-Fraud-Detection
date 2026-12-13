# Credit Card Fraud Detection: Cost-Sensitive Machine Learning

[![CI](https://github.com/Premchand006/Credit-Card-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Premchand006/Credit-Card-Fraud-Detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-red)

Detect fraudulent credit card transactions with scikit-learn, using a **leakage-free,
time-based evaluation** and a **cost-sensitive decision threshold** that weighs a missed
fraud against a false alarm. Includes command-line tools for training, batch scoring and
EDA, plus an interactive **Streamlit dashboard**.

Dataset: [ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 European card transactions over 48 hours, of which 492 (0.173%) are fraud.
Features `V1`–`V28` are PCA components; `Time` and `Amount` are raw.

## Results

Test set = the last 30% of the timeline (85,443 transactions, 108 frauds), never used for
training or tuning. Costs: missed fraud = 10, false alarm = 1.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Cost | Time-series CV PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.695 | 0.759 | 0.726 | **0.979** | 0.780 | 296 | 0.768 ± 0.090 |
| **Random Forest** | 0.891 | **0.759** | 0.820 | 0.969 | **0.804** | **270** | **0.791 ± 0.069** |
| K-Nearest Neighbors | **0.942** | 0.750 | **0.835** | 0.912 | 0.781 | 275 | 0.636 ± 0.068 |

Random Forest has the lowest business cost and the best ranking quality (PR-AUC), and it
is the most stable across time-series folds, so it is the default model. Reproduce with
`fraud-train --model all --cv-folds 5`.

## Quick start

```bash
git clone https://github.com/Premchand006/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

fraud-download                          # fetch the dataset (~150 MB) into data/
fraud-train --model all --cv-folds 5    # train, evaluate and save all three models
streamlit run app/streamlit_app.py      # open the dashboard
```

### Command-line tools

| Command | What it does |
| --- | --- |
| `fraud-download` | Downloads the dataset from OpenML (ID 1597) to `data/creditcard.csv`. You can also use the Kaggle CSV directly. |
| `fraud-train` | Trains `random_forest` (default), `logistic_regression`, `knn` or `all`. Options: `--cost-fn`, `--cost-fp`, `--cv-folds`, `--metrics-json`, `--no-save`. |
| `fraud-predict FILE.csv` | Scores raw transactions (`Time`, `V1`–`V28`, `Amount`) with the newest saved model, or with `--model PATH`. Writes `fraud_probability` and `is_fraud`. |
| `fraud-eda` | Writes summary stats and figures to `reports/`. |

Example: `fraud-predict data/unseen_creditcard_sample.csv --output predictions.csv`

### Dashboard

- **Evaluation:** test metrics, confusion matrix, precision-recall curve, cost vs threshold, feature importance.
- **Cost sliders:** re-pick the threshold instantly without retraining.
- **Missed frauds:** the false negatives, ranked by model score.
- **Data:** class balance and fraud rate by hour.
- **Score new transactions:** upload a CSV, then download predictions.
- **Save / load:** saves only when you click **Save this model**, and lists every saved version.

## Methodology

1. **Features:** `Hour` = hour-of-day proxy from `Time` (seconds since the first transaction), and `LogAmount` = `log1p(Amount)`. The raw `Time` and `Amount` columns are dropped.
2. **Chronological split:** fit (first ~60%) → validation (next ~10%) → test (last 30%). Rows that share a timestamp never straddle a boundary.
3. **Pipeline:** `SelectKBest(f_classif, k=20)` → `StandardScaler` → classifier, fit on the fit period only. Class imbalance is handled with `class_weight="balanced"` for Logistic Regression and Random Forest.
4. **Cost-sensitive threshold:** picks the cut that minimises `cost_fn·FN + cost_fp·FP` on the **validation** period. The search is exact over every distinct score in O(n log n), not over a fixed 100-point grid.
5. **Evaluation:** test-period precision, recall, F1, ROC-AUC, PR-AUC (average precision) and total cost. Cross-validation is forward-chaining (`TimeSeriesSplit`) within the fit period.
6. **Persistence:** one `.joblib` bundle per model (pipeline + threshold + metadata) with a readable `.json` sidecar.

### Corrections to the original notebook

The first version (archived in [`notebooks/group-14.ipynb`](notebooks/group-14.ipynb)) reported
Random Forest precision 0.943 / recall 0.769. Those numbers were optimistic because:

- **Feature selection saw the test set:** `SelectKBest` was fit on all rows. It now lives inside the pipeline.
- **The threshold was tuned on the test set:** it was picked to minimise cost on the same rows it was scored on. It is now picked on a separate validation period.
- **Cross-validation was shuffled:** k-fold mixed future and past transactions, and the scaler was fit before splitting. It is now forward-chaining, with preprocessing refit inside each fold.
- **PR-AUC was trapezoidal:** trapezoidal integration of the PR curve overstates it. It is now average precision.

The dashboard also had bugs, now fixed:

- It retrained and saved a new model on every widget interaction.
- Scoring an uploaded CSV crashed, because `Hour` and `LogAmount` were never derived for it.
- The README pointed to a file that did not exist.

### Limitations

- **Noisy threshold:** the validation period has only 24 frauds, so the chosen threshold is noisy. Treat it as a starting point and monitor it in production.
- **`Hour` is approximate:** it assumes the capture started at midnight.
- **Only trust your own bundles:** model files are pickles, so never load a bundle from an untrusted source.

## Project structure

```text
├── app/streamlit_app.py         # dashboard
├── src/fraud_detection/
│   ├── config.py                # paths, column names, split fractions, default costs
│   ├── data.py                  # loading, schema checks, features, time split, download
│   ├── models.py                # leakage-safe pipelines
│   ├── thresholds.py            # exact cost-optimal threshold search
│   ├── evaluate.py              # metrics, time-series CV
│   ├── persistence.py           # model bundles
│   ├── train.py / predict.py / eda.py   # CLIs
│   └── plots.py                 # shared figures
├── tests/                       # pytest suite (synthetic data, no download needed)
├── data/unseen_creditcard_sample.csv
└── notebooks/group-14.ipynb     # original exploratory notebook (archived)
```

## Development

```bash
pip install -e ".[app,dev]"
pytest          # 107 tests, ~3 s
ruff check . && ruff format --check .
```

CI runs lint and tests on Python 3.10 and 3.12 for every push and pull request.

## Contributors

- [@Premchand006](https://github.com/Premchand006)
- [@Sri-Krishna-V](https://github.com/Sri-Krishna-V)

See the [full contributor list](https://github.com/Premchand006/Credit-Card-Fraud-Detection/graphs/contributors).

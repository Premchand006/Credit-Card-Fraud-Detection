from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import AMOUNT_COL, PCA_COLS, TARGET, TIME_COL

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "data" / "unseen_creditcard_sample.csv"


def make_transactions(n: int = 4000, fraud_rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with the real schema; frauds are shifted on a few PCA axes."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, len(PCA_COLS)))
    X[:, [2, 9, 13]] -= 2.5 * y[:, None]  # V3, V10, V14 separate the classes
    df = pd.DataFrame(X, columns=PCA_COLS)
    df.insert(0, TIME_COL, np.sort(rng.integers(0, 172_800, size=n)).astype(float))
    df[AMOUNT_COL] = rng.exponential(80, size=n).round(2)
    df[TARGET] = y
    return df


@pytest.fixture
def transactions() -> pd.DataFrame:
    return make_transactions()


@pytest.fixture
def transactions_csv(tmp_path, transactions) -> Path:
    path = tmp_path / "creditcard.csv"
    transactions.to_csv(path, index=False)
    return path

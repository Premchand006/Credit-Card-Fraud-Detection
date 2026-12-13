"""Loading, validating, feature engineering and time-based splitting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AMOUNT_COL,
    DEFAULT_DATA_PATH,
    MODEL_INPUT_FEATURES,
    OPENML_DATA_ID,
    RAW_FEATURES,
    TARGET,
    TEST_FRACTION,
    TIME_COL,
    VALIDATION_FRACTION,
)

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24


class SchemaError(ValueError):
    """Raised when a transactions table is missing required columns."""


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required column(s): {', '.join(missing)}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features derived from raw columns. Returns a new frame.

    ``Time`` is seconds elapsed since the first transaction in the dataset, so
    ``Hour`` is an hour-of-day *proxy* that assumes the capture started at midnight.
    """
    validate_columns(df, [TIME_COL, AMOUNT_COL])
    out = df.copy()
    out["Hour"] = (out[TIME_COL] // SECONDS_PER_HOUR) % HOURS_PER_DAY
    out["LogAmount"] = np.log1p(out[AMOUNT_COL].clip(lower=0))
    return out


def load_transactions(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load a labelled dataset and return it with engineered features."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `fraud-download` or place creditcard.csv there."
        )
    df = pd.read_csv(path)
    validate_columns(df, [*RAW_FEATURES, TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return engineer_features(df)


def prepare_unlabelled(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare new transactions for scoring (labels are optional)."""
    validate_columns(df, RAW_FEATURES)
    return engineer_features(df)


@dataclass(frozen=True)
class TimeSplit:
    """Chronological split: fit -> validation (threshold tuning) -> test."""

    fit: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def train(self) -> pd.DataFrame:
        """Everything before the test period (fit + validation)."""
        return pd.concat([self.fit, self.validation])


def time_split(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> TimeSplit:
    """Split strictly by time so the model never sees the future.

    The test set is the last ``test_fraction`` of rows by time. The validation set is
    the last ``validation_fraction`` of the remaining training period. Rows sharing a
    timestamp always land on the same side of a cut.
    """
    if not (0 < test_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("Fractions must be in (0, 1).")
    ordered = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    times = ordered[TIME_COL].to_numpy()

    def cut(n_rows: int, fraction: float) -> int:
        idx = int(round(n_rows * (1 - fraction)))
        # Snap the cut to the first row carrying the boundary timestamp.
        return int(np.searchsorted(times[:n_rows], times[min(idx, n_rows - 1)], side="left"))

    test_start = cut(len(ordered), test_fraction)
    val_start = cut(test_start, validation_fraction)
    if not 0 < val_start < test_start < len(ordered):
        raise ValueError("Dataset is too small for the requested split.")
    return TimeSplit(
        fit=ordered.iloc[:val_start],
        validation=ordered.iloc[val_start:test_start],
        test=ordered.iloc[test_start:],
    )


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[MODEL_INPUT_FEATURES], df[TARGET]


def download_dataset(dest: str | Path = DEFAULT_DATA_PATH) -> Path:
    """Fetch the public dataset from OpenML and save it as CSV."""
    from sklearn.datasets import fetch_openml

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto")
    df = bunch.frame
    df[TARGET] = df[TARGET].astype(int)
    df[[*RAW_FEATURES, TARGET]].to_csv(dest, index=False)
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the credit card fraud dataset.")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args(argv)
    path = download_dataset(args.out)
    print(f"Saved dataset to {path}")


if __name__ == "__main__":
    main()

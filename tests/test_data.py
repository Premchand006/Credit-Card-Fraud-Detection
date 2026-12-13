import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import MODEL_INPUT_FEATURES, TARGET, TIME_COL
from fraud_detection.data import (
    SchemaError,
    engineer_features,
    load_transactions,
    prepare_unlabelled,
    time_split,
)

from .conftest import SAMPLE_CSV


def test_engineer_features_values():
    df = pd.DataFrame({TIME_COL: [0, 3599, 3600, 90_000], "Amount": [0.0, 1.0, np.e - 1, 9.0]})
    out = engineer_features(df)
    assert out["Hour"].tolist() == [0, 0, 1, 1]  # 90000 s = 25 h -> hour 1 of day 2
    np.testing.assert_allclose(out["LogAmount"], np.log1p(df["Amount"]))
    assert "Hour" not in df.columns, "input frame must not be mutated"


def test_engineer_features_clips_negative_amounts():
    out = engineer_features(pd.DataFrame({TIME_COL: [0], "Amount": [-5.0]}))
    assert out["LogAmount"].iloc[0] == 0.0


def test_missing_columns_raise():
    with pytest.raises(SchemaError, match="Amount"):
        prepare_unlabelled(pd.DataFrame({TIME_COL: [0]}))


def test_bundled_unseen_sample_has_scorable_schema():
    """Regression: the old app crashed on this file because Hour/LogAmount were absent."""
    prepared = prepare_unlabelled(pd.read_csv(SAMPLE_CSV))
    assert set(MODEL_INPUT_FEATURES) <= set(prepared.columns)


def test_load_transactions(transactions_csv):
    df = load_transactions(transactions_csv)
    assert {"Hour", "LogAmount"} <= set(df.columns)
    assert df[TARGET].dtype.kind == "i"


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="fraud-download"):
        load_transactions(tmp_path / "nope.csv")


def test_time_split_is_chronological_and_complete(transactions):
    split = time_split(engineer_features(transactions))
    assert split.fit[TIME_COL].max() < split.validation[TIME_COL].min()
    assert split.validation[TIME_COL].max() < split.test[TIME_COL].min()
    assert len(split.fit) + len(split.validation) + len(split.test) == len(transactions)
    assert len(split.test) == pytest.approx(0.30 * len(transactions), rel=0.02)
    assert len(split.train) == len(split.fit) + len(split.validation)


def test_time_split_keeps_tied_timestamps_together():
    df = pd.DataFrame({TIME_COL: [0, 1, 2, 3, 5, 5, 5, 5, 8, 9], TARGET: 0})
    split = time_split(df, test_fraction=0.4, validation_fraction=0.2)
    assert not set(split.validation[TIME_COL]) & set(split.test[TIME_COL])
    assert not set(split.fit[TIME_COL]) & set(split.validation[TIME_COL])


def test_time_split_rejects_bad_fractions(transactions):
    with pytest.raises(ValueError):
        time_split(transactions, test_fraction=1.0)

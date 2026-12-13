import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection import predict as predict_cli
from fraud_detection import train as train_cli
from fraud_detection.config import MODEL_INPUT_FEATURES, RAW_FEATURES, TARGET
from fraud_detection.data import engineer_features, time_split, xy
from fraud_detection.models import MODEL_FACTORIES, build_pipeline, feature_importances
from fraud_detection.persistence import list_bundles, load_bundle, save_bundle
from fraud_detection.train import train_and_evaluate

from .conftest import SAMPLE_CSV


@pytest.fixture
def prepared(transactions):
    return engineer_features(transactions)


@pytest.mark.parametrize("name", list(MODEL_FACTORIES))
def test_train_and_evaluate_all_models(prepared, name):
    result = train_and_evaluate(prepared, name)
    m = result.metrics
    assert np.isfinite(result.bundle.threshold)
    assert m["roc_auc"] > 0.9, "synthetic classes are well separated"
    assert m["true_positives"] + m["false_negatives"] == int(result.split.test[TARGET].sum())
    assert len(result.bundle.metadata["selected_features"]) == 20


def test_feature_selection_is_fit_on_training_rows_only(prepared):
    """Regression: SelectKBest used to be fit on the full dataset, test rows included."""
    split = time_split(prepared)
    X_fit, y_fit = xy(split.fit)
    pipe = build_pipeline("logistic_regression").fit(X_fit, y_fit)
    from sklearn.feature_selection import f_classif

    expected, _ = f_classif(X_fit, y_fit)
    np.testing.assert_allclose(pipe.named_steps["select"].scores_, expected, rtol=1e-6)


def test_threshold_is_tuned_on_validation_not_test(prepared, monkeypatch):
    seen = {}
    import fraud_detection.train as train_mod

    real = train_mod.find_cost_optimal_threshold

    def spy(y, s, cost_fn, cost_fp):
        seen["n"] = len(y)
        return real(y, s, cost_fn, cost_fp)

    monkeypatch.setattr(train_mod, "find_cost_optimal_threshold", spy)
    result = train_and_evaluate(prepared, "logistic_regression")
    assert seen["n"] == len(result.split.validation)


def test_retune_changes_threshold_with_costs(prepared):
    result = train_and_evaluate(prepared, "logistic_regression")
    t_cheap_fn, _ = result.retune(cost_fn=1, cost_fp=50)
    t_costly_fn, m = result.retune(cost_fn=50, cost_fp=1)
    assert t_costly_fn <= t_cheap_fn
    assert m["cost"] == 50 * m["false_negatives"] + m["false_positives"]


def test_cross_validation_runs(prepared):
    result = train_and_evaluate(prepared, "logistic_regression", cv_folds=3)
    assert set(result.cv) == {"pr_auc", "roc_auc", "f1"}


def test_bundle_round_trip_and_scoring_raw_rows(tmp_path, prepared, transactions):
    result = train_and_evaluate(prepared, "random_forest")
    path = save_bundle(result.bundle, tmp_path)
    loaded = load_bundle(path)

    raw = transactions[RAW_FEATURES].head(50)
    np.testing.assert_allclose(loaded.score(raw), result.bundle.score(raw))
    out = loaded.predict(raw)
    assert {"fraud_probability", "is_fraud"} <= set(out.columns)
    assert out["fraud_probability"].between(0, 1).all()

    listed = list_bundles(tmp_path)
    assert listed[0]["path"] == str(path)
    assert listed[0]["model"] == "random_forest"
    assert json.loads(path.with_suffix(".json").read_text())["threshold"] == loaded.threshold


def test_load_bundle_rejects_other_pickles(tmp_path):
    import joblib

    path = tmp_path / "x.joblib"
    joblib.dump({"not": "a bundle"}, path)
    with pytest.raises(TypeError):
        load_bundle(path)


def test_feature_importances(prepared):
    split = time_split(prepared)
    X, y = xy(split.fit)
    for name in ("random_forest", "logistic_regression"):
        imp = feature_importances(build_pipeline(name).fit(X, y))
        assert len(imp) == 20
        assert set(imp) <= set(MODEL_INPUT_FEATURES)
    assert feature_importances(build_pipeline("knn").fit(X, y)) is None


def test_cli_train_then_predict_sample(tmp_path, transactions_csv, capsys):
    models_dir = tmp_path / "models"
    metrics_path = tmp_path / "metrics.json"
    train_cli.main(
        [
            "--data",
            str(transactions_csv),
            "--model",
            "logistic_regression",
            "--out",
            str(models_dir),
            "--metrics-json",
            str(metrics_path),
        ]
    )
    assert "threshold (picked on validation)" in capsys.readouterr().out
    assert "logistic_regression" in json.loads(metrics_path.read_text())

    bundle_path = next(models_dir.glob("*.joblib"))
    out_csv = tmp_path / "preds.csv"
    predict_cli.main([str(SAMPLE_CSV), "--model", str(bundle_path), "--output", str(out_csv)])
    preds = pd.read_csv(out_csv)
    assert len(preds) == len(pd.read_csv(SAMPLE_CSV))
    assert set(preds["is_fraud"].unique()) <= {0, 1}

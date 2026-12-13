"""Metrics and time-aware cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_validate


def classification_metrics(y_true, y_score, y_pred, cost_fn: float, cost_fp: float) -> dict:
    """Threshold-dependent and threshold-free metrics for the fraud class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        # Average precision is the step-wise PR-AUC; trapezoidal PR-AUC is optimistic.
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "cost": float(cost_fn * fn + cost_fp * fp),
    }


def time_series_cv(pipeline, X, y, n_splits: int = 5) -> dict[str, list[float]]:
    """Forward-chaining CV on chronologically ordered rows.

    Each fold trains on the past and scores the next block, so no fold uses future
    transactions. Scores are threshold-free (PR-AUC, ROC-AUC) plus F1 at 0.5.
    """
    results = cross_validate(
        clone(pipeline),
        X,
        y,
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=1,
    )
    return {
        name: [float(v) for v in results[f"test_{name}"]] for name in ("pr_auc", "roc_auc", "f1")
    }


def summarise_cv(scores: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in scores.items()}

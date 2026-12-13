"""Cost-sensitive decision threshold selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostCurve:
    thresholds: np.ndarray  # descending; predict fraud when score >= threshold
    costs: np.ndarray
    false_negatives: np.ndarray
    false_positives: np.ndarray

    @property
    def best_index(self) -> int:
        # argmin returns the first (highest) threshold among ties: fewest alerts.
        return int(np.argmin(self.costs))

    @property
    def best_threshold(self) -> float:
        return float(self.thresholds[self.best_index])

    @property
    def min_cost(self) -> float:
        return float(self.costs[self.best_index])


def cost_curve(y_true, y_score, cost_fn: float, cost_fp: float) -> CostCurve:
    """Exact misclassification cost at every distinct score, in O(n log n).

    Candidate thresholds sit midway between consecutive distinct scores (plus one
    above the maximum, i.e. "flag nothing"), so the chosen cut does not sit exactly
    on a training example and generalises a little better than a fixed grid.
    """
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("Costs must be non-negative.")
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_score must be 1-D arrays of equal length.")
    if y_true.size == 0:
        raise ValueError("Cannot pick a threshold from an empty set.")

    order = np.argsort(-y_score, kind="mergesort")
    scores = y_score[order]
    labels = y_true[order]
    n_pos = labels.sum()

    # Last index of each run of equal scores.
    group_ends = np.r_[np.flatnonzero(np.diff(scores)), scores.size - 1]
    tp = np.cumsum(labels)[group_ends]
    fp = group_ends + 1 - tp

    distinct = scores[group_ends]
    lower = np.r_[distinct[1:], -np.inf]
    mid = (distinct + lower) / 2
    # Fall back to the score itself when the midpoint is not strictly above the
    # next score (adjacent floats) or is undefined (lowest group).
    cuts = np.where(np.isfinite(mid) & (mid > lower), mid, distinct)

    thresholds = np.r_[np.nextafter(distinct[0], np.inf), cuts]
    fp_all = np.r_[0, fp]
    fn_all = np.r_[n_pos, n_pos - tp]
    costs = cost_fn * fn_all + cost_fp * fp_all
    return CostCurve(thresholds, costs, fn_all, fp_all)


def find_cost_optimal_threshold(
    y_true, y_score, cost_fn: float, cost_fp: float
) -> tuple[float, float]:
    """Return ``(threshold, min_cost)`` minimising ``cost_fn*FN + cost_fp*FP``."""
    curve = cost_curve(y_true, y_score, cost_fn, cost_fp)
    return curve.best_threshold, curve.min_cost


def apply_threshold(y_score, threshold: float) -> np.ndarray:
    return (np.asarray(y_score) >= threshold).astype(int)

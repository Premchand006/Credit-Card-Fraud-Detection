"""Matplotlib figures shared by the EDA script and the dashboard."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe; Streamlit renders Figure objects directly

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .config import AMOUNT_COL, PCA_COLS, TARGET  # noqa: E402
from .thresholds import CostCurve  # noqa: E402

LEGIT_COLOR, FRAUD_COLOR = "#3b82f6", "#ef4444"
LABELS = ["Legit", "Fraud"]


def class_balance(df: pd.DataFrame) -> Figure:
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(LABELS, counts.to_numpy(), color=[LEGIT_COLOR, FRAUD_COLOR])
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Class balance")
    total = counts.sum()
    for bar, n in zip(bars, counts, strict=True):
        ax.annotate(
            f"{n:,} ({n / total:.3%})",
            (bar.get_x() + bar.get_width() / 2, n),
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    return fig


def class_feature_means(df: pd.DataFrame) -> Figure:
    """Mean of each PCA feature and Amount per class (replaces the four-panel heatmap)."""
    cols = [*PCA_COLS, AMOUNT_COL]
    means = df.groupby(TARGET)[cols].mean().T
    means.columns = LABELS
    fig, ax = plt.subplots(figsize=(5, 11))
    sns.heatmap(
        means.drop(index=AMOUNT_COL), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax
    )
    ax.set_title(
        "Mean feature value by class\n"
        f"(mean Amount: legit {means.loc[AMOUNT_COL, 'Legit']:.1f}, "
        f"fraud {means.loc[AMOUNT_COL, 'Fraud']:.1f})"
    )
    fig.tight_layout()
    return fig


def correlation_heatmap(df: pd.DataFrame) -> Figure:
    corr = df.select_dtypes("number").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0, linewidths=0.3, ax=ax)
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    return fig


def fraud_rate_by_hour(df: pd.DataFrame) -> Figure:
    rate = df.groupby("Hour")[TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(rate.index, rate.to_numpy(), color=FRAUD_COLOR)
    ax.set_xlabel("Hour of day (proxy from Time)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour")
    fig.tight_layout()
    return fig


def confusion(cm: np.ndarray, title: str = "Confusion matrix") -> Figure:
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def precision_recall(y_true, y_score, ap: float, threshold: float | None = None) -> Figure:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color="#7c3aed", label=f"Average precision = {ap:.3f}")
    if threshold is not None and thresholds.size:
        i = min(np.searchsorted(thresholds, threshold), thresholds.size - 1)
        ax.scatter(recall[i], precision[i], color="black", zorder=3, label="Chosen threshold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve (test)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def cost_vs_threshold(curve: CostCurve, chosen: float) -> Figure:
    t = np.clip(curve.thresholds, 0, 1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.step(t, curve.costs, where="post", color="#0f766e")
    ax.axvline(chosen, color="black", linestyle="--", label=f"Chosen = {chosen:.3f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Total cost (validation)")
    ax.set_yscale("log")
    ax.set_title("Cost vs threshold")
    ax.legend()
    fig.tight_layout()
    return fig


def importances(values: dict[str, float], title: str) -> Figure:
    s = pd.Series(values).sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(s) + 1))
    ax.barh(s.index, s.to_numpy(), color="#f97316")
    ax.set_title(title)
    fig.tight_layout()
    return fig

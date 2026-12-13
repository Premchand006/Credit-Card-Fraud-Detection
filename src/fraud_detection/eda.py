"""Exploratory analysis: summary statistics and figures written to reports/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from . import plots
from .config import AMOUNT_COL, DEFAULT_DATA_PATH, REPORTS_DIR, TARGET
from .data import load_transactions


def summarise(df) -> dict:
    frauds = int(df[TARGET].sum())
    return {
        "rows": len(df),
        "frauds": frauds,
        "fraud_rate_pct": round(100 * frauds / len(df), 4),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "time_span_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600, 1),
        "amount_median": {
            "legit": float(df.loc[df[TARGET] == 0, AMOUNT_COL].median()),
            "fraud": float(df.loc[df[TARGET] == 1, AMOUNT_COL].median()),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate EDA figures and summary.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    df = load_transactions(args.data)
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    figures = {
        "class_balance": plots.class_balance(df),
        "feature_means_by_class": plots.class_feature_means(df),
        "correlation_heatmap": plots.correlation_heatmap(df),
        "fraud_rate_by_hour": plots.fraud_rate_by_hour(df),
    }
    for name, fig in figures.items():
        fig.savefig(fig_dir / f"{name}.png", dpi=120)
        plt.close(fig)

    summary = summarise(df)
    (args.out / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()

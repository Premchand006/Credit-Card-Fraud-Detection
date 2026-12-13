"""Train, tune the decision threshold, evaluate and save a model.

Protocol (all splits chronological):
  fit set        -> fit scaler, feature selector and classifier
  validation set -> choose the cost-optimal threshold
  test set       -> report final metrics, touched exactly once
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_COST_FN, DEFAULT_COST_FP, DEFAULT_DATA_PATH, MODELS_DIR, TARGET
from .data import TimeSplit, load_transactions, time_split, xy
from .evaluate import classification_metrics, summarise_cv, time_series_cv
from .models import MODEL_FACTORIES, MODEL_LABELS, build_pipeline, selected_features
from .persistence import ModelBundle, new_version, save_bundle
from .thresholds import apply_threshold, find_cost_optimal_threshold


@dataclass
class TrainResult:
    bundle: ModelBundle
    split: TimeSplit
    validation_scores: np.ndarray
    test_scores: np.ndarray
    metrics: dict
    cv: dict | None

    def retune(self, cost_fn: float, cost_fp: float) -> tuple[float, dict]:
        """Re-pick the threshold for new costs without refitting the model."""
        threshold, _ = find_cost_optimal_threshold(
            self.split.validation[TARGET], self.validation_scores, cost_fn, cost_fp
        )
        y_test = self.split.test[TARGET]
        metrics = classification_metrics(
            y_test,
            self.test_scores,
            apply_threshold(self.test_scores, threshold),
            cost_fn,
            cost_fp,
        )
        return threshold, metrics


def train_and_evaluate(
    data: pd.DataFrame,
    model_name: str,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
    cv_folds: int = 0,
) -> TrainResult:
    split = time_split(data)
    X_fit, y_fit = xy(split.fit)
    X_val, y_val = xy(split.validation)
    X_test, y_test = xy(split.test)
    if y_fit.nunique() < 2 or y_val.sum() == 0:
        raise ValueError("Both the fit and validation periods must contain fraud cases.")

    pipeline = build_pipeline(model_name)
    cv = summarise_cv(time_series_cv(pipeline, X_fit, y_fit, cv_folds)) if cv_folds > 1 else None

    started = time.perf_counter()
    pipeline.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - started

    val_scores = pipeline.predict_proba(X_val)[:, 1]
    threshold, val_cost = find_cost_optimal_threshold(y_val, val_scores, cost_fn, cost_fp)

    test_scores = pipeline.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(
        y_test, test_scores, apply_threshold(test_scores, threshold), cost_fn, cost_fp
    )

    metadata = {
        "model": model_name,
        "model_label": MODEL_LABELS[model_name],
        "version": new_version(),
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "validation_cost": val_cost,
        "selected_features": selected_features(pipeline),
        "fit_seconds": round(fit_seconds, 2),
        "rows": {
            "fit": len(split.fit),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "frauds": {
            "fit": int(y_fit.sum()),
            "validation": int(y_val.sum()),
            "test": int(y_test.sum()),
        },
        "test_metrics": metrics,
        "cv": cv,
    }
    return TrainResult(
        bundle=ModelBundle(pipeline, threshold, metadata),
        split=split,
        validation_scores=val_scores,
        test_scores=test_scores,
        metrics=metrics,
        cv=cv,
    )


def format_report(result: TrainResult) -> str:
    m, meta = result.metrics, result.bundle.metadata
    lines = [
        f"== {meta['model_label']} ==",
        f"rows fit/val/test: {meta['rows']['fit']}/{meta['rows']['validation']}/"
        f"{meta['rows']['test']}  (frauds {meta['frauds']['fit']}/"
        f"{meta['frauds']['validation']}/{meta['frauds']['test']})",
        f"threshold (picked on validation): {result.bundle.threshold:.4f}",
        f"test  precision {m['precision']:.3f}  recall {m['recall']:.3f}  f1 {m['f1']:.3f}",
        f"      roc_auc {m['roc_auc']:.3f}  pr_auc {m['pr_auc']:.3f}  cost {m['cost']:.0f}"
        f"  (FN {m['false_negatives']}, FP {m['false_positives']})",
    ]
    if result.cv:
        cv = result.cv
        lines.append(
            "time-series CV  pr_auc {:.3f} +/- {:.3f}  roc_auc {:.3f} +/- {:.3f}".format(
                cv["pr_auc"]["mean"],
                cv["pr_auc"]["std"],
                cv["roc_auc"]["mean"],
                cv["roc_auc"]["std"],
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate fraud detection models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--model",
        choices=[*MODEL_FACTORIES, "all"],
        default="random_forest",
        help="Model to train (default: random_forest).",
    )
    parser.add_argument("--cost-fn", type=float, default=DEFAULT_COST_FN)
    parser.add_argument("--cost-fp", type=float, default=DEFAULT_COST_FP)
    parser.add_argument(
        "--cv-folds", type=int, default=0, help="Time-series CV folds on the fit set (0 = skip)."
    )
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    parser.add_argument("--no-save", action="store_true", help="Evaluate only.")
    parser.add_argument("--metrics-json", type=Path, help="Write all results to this JSON file.")
    args = parser.parse_args(argv)

    data = load_transactions(args.data)
    names = list(MODEL_FACTORIES) if args.model == "all" else [args.model]
    summary = {}
    for name in names:
        result = train_and_evaluate(data, name, args.cost_fn, args.cost_fp, args.cv_folds)
        print(format_report(result), end="\n\n")
        summary[name] = result.bundle.metadata
        if not args.no_save:
            print(f"saved -> {save_bundle(result.bundle, args.out)}\n")
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

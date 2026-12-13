"""Streamlit dashboard for the fraud detection models.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fraud_detection import plots
from fraud_detection.config import (
    DEFAULT_COST_FN,
    DEFAULT_COST_FP,
    DEFAULT_DATA_PATH,
    MODEL_INPUT_FEATURES,
    MODELS_DIR,
    RAW_FEATURES,
    TARGET,
)
from fraud_detection.data import SchemaError, load_transactions, prepare_unlabelled
from fraud_detection.models import MODEL_LABELS, feature_importances
from fraud_detection.persistence import (
    ModelBundle,
    list_bundles,
    load_bundle,
    new_version,
    save_bundle,
)
from fraud_detection.thresholds import apply_threshold, cost_curve
from fraud_detection.train import TrainResult, train_and_evaluate

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner="Loading transactions…")
def get_data(path: str, mtime: float) -> pd.DataFrame:  # mtime busts the cache on change
    return load_transactions(path)


@st.cache_resource(show_spinner="Training model… (runs once per model)")
def get_trained(model_name: str, path: str, mtime: float, _data: pd.DataFrame) -> TrainResult:
    return train_and_evaluate(_data, model_name)


@st.cache_resource(show_spinner="Loading saved model…")
def get_bundle(path: str):
    return load_bundle(path)


def show(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("💳 Fraud Detection")
data_path = st.sidebar.text_input("Labelled dataset (CSV)", str(DEFAULT_DATA_PATH))
data_file = Path(data_path)
data = None
if data_file.exists():
    try:
        data = get_data(str(data_file), data_file.stat().st_mtime)
    except SchemaError as exc:
        st.sidebar.error(str(exc))
else:
    st.sidebar.warning("Dataset not found. Run `fraud-download`, or load a saved model below.")

saved = list_bundles(MODELS_DIR)
sources = (["Train in app"] if data is not None else []) + (["Saved model"] if saved else [])
if not sources:
    st.title("Credit Card Fraud Detection")
    st.error("No dataset and no saved models. Run `fraud-download` then `fraud-train`.")
    st.stop()
source = st.sidebar.radio("Model source", sources)

st.sidebar.subheader("Misclassification costs")
cost_fn = st.sidebar.number_input("Cost of a missed fraud (FN)", 0.0, 1000.0, DEFAULT_COST_FN)
cost_fp = st.sidebar.number_input("Cost of a false alarm (FP)", 0.0, 1000.0, DEFAULT_COST_FP)

result: TrainResult | None = None
if source == "Train in app":
    model_name = st.sidebar.selectbox(
        "Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, index=1
    )
    result = get_trained(model_name, str(data_file), data_file.stat().st_mtime, data)
    # Threshold is re-picked on the validation period for the current costs: no refit.
    threshold, metrics = result.retune(cost_fn, cost_fp)
    pipeline = result.bundle.pipeline
    label = MODEL_LABELS[model_name]
    if st.sidebar.button("💾 Save this model"):
        meta = {
            **result.bundle.metadata,
            "version": new_version(),
            "cost_fn": cost_fn,
            "cost_fp": cost_fp,
            "test_metrics": metrics,
        }
        path = save_bundle(ModelBundle(pipeline, threshold, meta), MODELS_DIR)
        st.sidebar.success(f"Saved {path.name}")
else:
    options = {
        f"{m.get('model_label', m['model'])} · {m['version']} "
        f"(FN {m.get('cost_fn')}, FP {m.get('cost_fp')})": m
        for m in saved
    }
    meta = options[st.sidebar.selectbox("Saved model", list(options))]
    bundle = get_bundle(meta["path"])
    pipeline, threshold, label = bundle.pipeline, bundle.threshold, meta.get("model_label", "")
    metrics = meta.get("test_metrics")
    st.sidebar.caption(f"Threshold fixed at save time: {threshold:.4f}")

# ---------------------------------------------------------------- header
st.title("Credit Card Fraud Detection")
st.caption(
    "Chronological split: the model is fit on the earliest transactions, the decision "
    "threshold is chosen on the following period, and metrics are reported on the "
    "final 30%, which the model never saw."
)

tab_eval, tab_errors, tab_data, tab_score = st.tabs(
    ["📈 Evaluation", "🔍 Missed frauds", "📊 Data", "🧮 Score new transactions"]
)

# ---------------------------------------------------------------- evaluation
with tab_eval:
    st.subheader(f"{label}: test-period performance")
    if metrics is None:
        st.info("This saved model has no stored test metrics.")
    else:
        c = st.columns(6)
        c[0].metric("Precision", f"{metrics['precision']:.3f}")
        c[1].metric("Recall", f"{metrics['recall']:.3f}")
        c[2].metric("F1", f"{metrics['f1']:.3f}")
        c[3].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        c[4].metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
        c[5].metric("Total cost", f"{metrics['cost']:,.0f}")
        st.caption(f"Decision threshold: **{threshold:.4f}**")

    if result is not None:
        y_test = result.split.test[TARGET].to_numpy()
        y_pred = apply_threshold(result.test_scores, threshold)
        cm = np.array(
            [
                [metrics["true_negatives"], metrics["false_positives"]],
                [metrics["false_negatives"], metrics["true_positives"]],
            ]
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            show(plots.confusion(cm))
        with col2:
            show(plots.precision_recall(y_test, result.test_scores, metrics["pr_auc"], threshold))
        with col3:
            curve = cost_curve(
                result.split.validation[TARGET], result.validation_scores, cost_fn, cost_fp
            )
            show(plots.cost_vs_threshold(curve, threshold))

        if result.cv:
            st.caption(
                "Time-series CV PR-AUC: "
                f"{result.cv['pr_auc']['mean']:.3f} ± {result.cv['pr_auc']['std']:.3f}"
            )

    imp = feature_importances(pipeline)
    if imp:
        st.subheader("What drives the model")
        kind = "impurity importance" if "Forest" in label else "|coefficient| (scaled inputs)"
        show(plots.importances(imp, f"Feature {kind}"))

# ---------------------------------------------------------------- errors
with tab_errors:
    if result is None:
        st.info("Missed-fraud analysis needs the labelled dataset (choose 'Train in app').")
    else:
        test = result.split.test.assign(fraud_probability=result.test_scores)
        missed = test[(test[TARGET] == 1) & (y_pred == 0)]
        st.subheader(f"{len(missed)} of {int(test[TARGET].sum())} test frauds were missed")
        st.dataframe(
            missed.sort_values("fraud_probability", ascending=False),
            hide_index=True,
        )

# ---------------------------------------------------------------- data
with tab_data:
    if data is None:
        st.info("Load the labelled dataset to explore it.")
    else:
        n, frauds = len(data), int(data[TARGET].sum())
        c = st.columns(3)
        c[0].metric("Transactions", f"{n:,}")
        c[1].metric("Frauds", f"{frauds:,}")
        c[2].metric("Fraud rate", f"{frauds / n:.3%}")
        col1, col2 = st.columns(2)
        with col1:
            show(plots.class_balance(data))
        with col2:
            show(plots.fraud_rate_by_hour(data))

# ---------------------------------------------------------------- scoring
with tab_score:
    st.write(
        "Upload a CSV with the raw columns `Time`, `V1`–`V28` and `Amount`. "
        "`Hour` and `LogAmount` are derived automatically."
    )
    uploaded = st.file_uploader("Transactions CSV", type=["csv"])
    if uploaded is not None:
        new = pd.read_csv(uploaded)
        missing = [c for c in RAW_FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing column(s): {', '.join(missing)}")
        else:
            features = prepare_unlabelled(new)[MODEL_INPUT_FEATURES]
            probs = pipeline.predict_proba(features)[:, 1]
            out = new.assign(fraud_probability=probs, is_fraud=apply_threshold(probs, threshold))
            st.metric("Flagged as fraud", f"{int(out['is_fraud'].sum())} / {len(out)}")
            st.dataframe(
                out.sort_values("fraud_probability", ascending=False),
                hide_index=True,
            )
            st.download_button(
                "Download predictions",
                out.to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{dt.datetime.now():%Y%m%d_%H%M%S}.csv",
                mime="text/csv",
            )

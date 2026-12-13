"""Save and load a trained model as a single versioned bundle.

A bundle holds the fitted pipeline (scaler + feature selector + classifier), the
decision threshold and its metadata, so a prediction can never be made with a
mismatched scaler or feature list. A JSON copy of the metadata sits next to it.

Security: bundles are pickles. Only load bundles you created yourself.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from . import __version__
from .config import MODEL_INPUT_FEATURES
from .data import prepare_unlabelled
from .thresholds import apply_threshold

BUNDLE_SUFFIX = ".joblib"


@dataclass
class ModelBundle:
    pipeline: Pipeline
    threshold: float
    metadata: dict = field(default_factory=dict)

    def score(self, transactions: pd.DataFrame) -> np.ndarray:
        """Fraud probabilities for raw transactions (Time, V1..V28, Amount)."""
        features = prepare_unlabelled(transactions)[MODEL_INPUT_FEATURES]
        return self.pipeline.predict_proba(features)[:, 1]

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        scores = self.score(transactions)
        out = transactions.copy()
        out["fraud_probability"] = scores
        out["is_fraud"] = apply_threshold(scores, self.threshold)
        return out


def new_version() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def save_bundle(bundle: ModelBundle, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        **bundle.metadata,
        "threshold": bundle.threshold,
        "package_version": __version__,
        "sklearn_version": sklearn.__version__,
        "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    meta.setdefault("version", new_version())
    stem = f"{meta.get('model', 'model')}_{meta['version']}"
    path = directory / f"{stem}{BUNDLE_SUFFIX}"
    joblib.dump(ModelBundle(bundle.pipeline, bundle.threshold, meta), path, compress=3)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_bundle(path: str | Path) -> ModelBundle:
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} is not a fraud-detection model bundle.")
    return bundle


def list_bundles(directory: str | Path) -> list[dict]:
    """Metadata of saved bundles, newest first, read from the JSON sidecars."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    entries = []
    for meta_path in directory.glob("*.json"):
        bundle_path = meta_path.with_suffix(BUNDLE_SUFFIX)
        if not bundle_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        entries.append({**meta, "path": str(bundle_path)})
    return sorted(entries, key=lambda m: m.get("saved_at", ""), reverse=True)

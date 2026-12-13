"""Model definitions as leakage-safe scikit-learn pipelines."""

from __future__ import annotations

from collections.abc import Callable

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import N_SELECTED_FEATURES, RANDOM_STATE


def _logistic_regression() -> ClassifierMixin:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)


def _random_forest() -> ClassifierMixin:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _knn() -> ClassifierMixin:
    return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)


MODEL_FACTORIES: dict[str, Callable[[], ClassifierMixin]] = {
    "logistic_regression": _logistic_regression,
    "random_forest": _random_forest,
    "knn": _knn,
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "knn": "K-Nearest Neighbors",
}


def build_pipeline(name: str, k_features: int = N_SELECTED_FEATURES) -> Pipeline:
    """Feature selection, scaling and the classifier in one estimator.

    Keeping selection inside the pipeline means it is fit on training rows only,
    including inside every cross-validation fold.
    """
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODEL_FACTORIES)}")
    return Pipeline(
        [
            # Select first so feature names survive; the ANOVA F-test is scale-invariant.
            ("select", SelectKBest(f_classif, k=k_features)),
            ("scaler", StandardScaler()),
            ("clf", MODEL_FACTORIES[name]()),
        ]
    )


def selected_features(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["select"].get_feature_names_out())


def feature_importances(pipeline: Pipeline) -> dict[str, float] | None:
    """Impurity importances for tree models, |coef| for linear ones, else ``None``."""
    clf = pipeline.named_steps["clf"]
    names = selected_features(pipeline)
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        values = abs(clf.coef_[0])
    else:
        return None
    return dict(sorted(zip(names, map(float, values), strict=True), key=lambda kv: -kv[1]))

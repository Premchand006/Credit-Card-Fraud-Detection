"""Project-wide constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "creditcard.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = [TIME_COL, *PCA_COLS, AMOUNT_COL]
ENGINEERED_FEATURES = ["Hour", "LogAmount"]
# Inputs to the model: raw Time/Amount are replaced by their engineered versions.
MODEL_INPUT_FEATURES = [*PCA_COLS, *ENGINEERED_FEATURES]

RANDOM_STATE = 42
TEST_FRACTION = 0.30  # last 30% of the timeline, as in the original study
VALIDATION_FRACTION = 0.15  # last 15% of the training period, used only to pick the threshold
N_SELECTED_FEATURES = 20

DEFAULT_COST_FN = 10.0  # a missed fraud
DEFAULT_COST_FP = 1.0  # a false alarm

# OpenML mirror of the ULB / Kaggle "Credit Card Fraud Detection" dataset.
OPENML_DATA_ID = 1597

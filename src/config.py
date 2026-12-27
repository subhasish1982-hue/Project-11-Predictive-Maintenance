"""Central configuration for the Predictive Maintenance MLOps project.

All paths, column definitions, hyperparameter grids and deployment options are
defined once here so that the notebook, GitHub Actions pipeline, Streamlit app
and Hugging Face Space stay consistent.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "engine_data.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TRAIN_FILE = ARTIFACTS_DIR / "train.csv"
TEST_FILE = ARTIFACTS_DIR / "test.csv"
SPLIT_BUNDLE_FILE = ARTIFACTS_DIR / "train-test-splits.zip"
DATASET_SUMMARY_FILE = ARTIFACTS_DIR / "dataset_summary.json"
PREPARATION_REPORT_FILE = ARTIFACTS_DIR / "preparation_report.json"
SPLIT_SUMMARY_FILE = ARTIFACTS_DIR / "split_summary.json"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
XGBOOST_NATIVE_PATH = MODELS_DIR / "best_model.json"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
METRICS_FILE = MODELS_DIR / "metrics.json"
EVALUATION_REPORT_FILE = MODELS_DIR / "evaluation_report.json"
FEATURE_IMPORTANCE_FILE = MODELS_DIR / "feature_importance.json"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
TUNING_RESULTS_FILE = EXPERIMENTS_DIR / "tuning_results.csv"
EXPERIMENT_RUNS_FILE = EXPERIMENTS_DIR / "experiment_runs.json"
MLFLOW_TRACKING_DIR = EXPERIMENTS_DIR / "mlruns"
MLFLOW_EXPERIMENT_NAME = "Predictive_Maintenance"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"

# ---------------------------------------------------------------------------
# Dataset and split configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "engine_condition"
RAW_TARGET_COLUMN = "Engine Condition"
NORMAL_LABEL = 0
FAILURE_LABEL = 1

# Raw source columns (with spaces) mapped to model-friendly snake_case names.
RAW_COLUMN_RENAMES = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}
EXPECTED_COLUMNS = list(RAW_COLUMN_RENAMES.keys())

FEATURE_COLUMNS = [
    "engine_rpm",
    "lub_oil_pressure",
    "fuel_pressure",
    "coolant_pressure",
    "lub_oil_temp",
    "coolant_temp",
]

# The engine dataset has no identifier, index or leakage columns. The list is
# kept explicit so the preparation stage can safely drop any such columns if a
# future dataset revision introduces them.
UNWANTED_COLUMNS = []

FEATURE_DISPLAY_NAMES = {
    "engine_rpm": "Engine RPM",
    "lub_oil_pressure": "Lube Oil Pressure",
    "fuel_pressure": "Fuel Pressure",
    "coolant_pressure": "Coolant Pressure",
    "lub_oil_temp": "Lube Oil Temperature",
    "coolant_temp": "Coolant Temperature",
}

FEATURE_UNITS = {
    "engine_rpm": "rev/min",
    "lub_oil_pressure": "bar",
    "fuel_pressure": "bar",
    "coolant_pressure": "bar",
    "lub_oil_temp": "deg C",
    "coolant_temp": "deg C",
}

# Input bounds and defaults for the Streamlit deployment app.
INPUT_RANGES = {
    "engine_rpm": {"min": 0.0, "max": 2500.0, "step": 1.0, "default": 746.0},
    "lub_oil_pressure": {"min": 0.0, "max": 8.0, "step": 0.05, "default": 3.16},
    "fuel_pressure": {"min": 0.0, "max": 22.0, "step": 0.1, "default": 6.20},
    "coolant_pressure": {"min": 0.0, "max": 8.0, "step": 0.05, "default": 2.17},
    "lub_oil_temp": {"min": 60.0, "max": 100.0, "step": 0.1, "default": 76.82},
    "coolant_temp": {"min": 50.0, "max": 200.0, "step": 0.1, "default": 78.35},
}

# ---------------------------------------------------------------------------
# Model building / hyperparameter tuning
# ---------------------------------------------------------------------------
MODELING_PARAMS = {
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
    "RandomForest": {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5],
    },
    "DecisionTree": {
        "max_depth": [3, 5, 8, None],
        "min_samples_split": [2, 5, 10],
    },
    "AdaBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.1, 0.5, 1.0],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
    },
    "Bagging": {
        "n_estimators": [50, 100],
        "max_samples": [0.8, 1.0],
        "max_features": [0.8, 1.0],
    },
}

TUNING_CV_FOLDS = 3
TUNING_SCORING = "roc_auc"

# ---------------------------------------------------------------------------
# Deployment configuration
# ---------------------------------------------------------------------------
HF_MODEL_REPO_ID = "Subhasish1982/predictive-maintenance-engine"
HF_SPACE_ID = "Subhasish1982/predictive-maintenance-demo"
GITHUB_REPO_URL = "https://github.com/subhasish1982-hue/Project-11-Predictive-Maintenance"

# Risk thresholds used to translate model probabilities into maintenance tiers.
RISK_HIGH_THRESHOLD = 0.75
RISK_MODERATE_THRESHOLD = 0.50

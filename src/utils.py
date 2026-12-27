"""Shared helpers for the Predictive Maintenance MLOps project.

The module centralises dataset summaries, workflow-artifact handling, metric
computation, JSON persistence and MLflow experiment logging so that the
notebook and every pipeline stage use the same logic.
"""

import hashlib
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from src import config
except ImportError:  # pragma: no cover - plain script fallback
    import config


# ---------------------------------------------------------------------------
# Generic persistence helpers
# ---------------------------------------------------------------------------
def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def save_json(payload, path) -> None:
    """Persist a JSON-serialisable payload, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def load_json(path):
    """Load JSON from disk, returning None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def sha256_file(path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Dataset summaries
# ---------------------------------------------------------------------------
def get_dataset_summary(dataframe: pd.DataFrame) -> dict:
    """Build a structured summary of the raw dataset."""
    target = config.TARGET_COLUMN
    raw_target = config.RAW_TARGET_COLUMN
    summary = {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "feature_names": [str(col) for col in dataframe.columns],
        "data_types": {str(k): str(v) for k, v in dataframe.dtypes.items()},
        "missing_values": {
            str(k): int(v) for k, v in dataframe.isna().sum().items()
        },
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "memory_usage_mb": float(
            dataframe.memory_usage(deep=True).sum() / (1024 * 1024)
        ),
        "target_column": str(target),
    }
    summary["class_distribution"] = {}
    summary["class_percentages"] = {}
    target_in_frame = raw_target if raw_target in dataframe.columns else target
    if target_in_frame in dataframe.columns:
        counts = dataframe[target_in_frame].value_counts().sort_index()
        total = int(counts.sum())
        summary["class_distribution"] = {
            str(k): int(v) for k, v in counts.items()
        }
        summary["class_percentages"] = {
            str(k): round(float(v) * 100.0 / total, 2)
            for k, v in counts.items()
        }
    return summary


def normalize_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Rename raw sensor columns to snake_case feature names."""
    return dataframe.rename(columns=config.RAW_COLUMN_RENAMES)


# ---------------------------------------------------------------------------
# Workflow artifact helpers
# ---------------------------------------------------------------------------
def create_split_bundle(
    train_file=None,
    test_file=None,
    bundle_file=None,
) -> dict:
    """Bundle train/test splits into a single workflow artifact archive.

    The archive mirrors the ``train-test-splits`` artifact exchanged between
    the Data Preparation and Model Training jobs of the GitHub Actions
    pipeline. GitHub Actions uploads the same two CSV files directly.
    """
    train_file = Path(config.TRAIN_FILE if train_file is None else train_file)
    test_file = Path(config.TEST_FILE if test_file is None else test_file)
    bundle_file = Path(
        config.SPLIT_BUNDLE_FILE if bundle_file is None else bundle_file
    )
    bundle_file.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "artifact_name": "train-test-splits",
        "created_at": utc_timestamp(),
        "target_column": config.TARGET_COLUMN,
        "feature_columns": list(config.FEATURE_COLUMNS),
        "files": {
            "train.csv": {"sha256": sha256_file(train_file)},
            "test.csv": {"sha256": sha256_file(test_file)},
        },
    }
    for name, file_path in (("train.csv", train_file), ("test.csv", test_file)):
        with open(file_path, "r", encoding="utf-8") as handle:
            manifest["files"][name]["rows"] = int(sum(1 for _ in handle) - 1)
        manifest["files"][name]["bytes"] = int(file_path.stat().st_size)

    with zipfile.ZipFile(bundle_file, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(train_file, arcname="train.csv")
        archive.write(test_file, arcname="test.csv")
        archive.writestr(
            "artifact_manifest.json",
            json.dumps(manifest, indent=2, default=_json_default),
        )

    save_json(manifest, config.ARTIFACTS_DIR / "artifact_manifest.json")
    return manifest


def load_split_bundle(bundle_file=None, extract_dir=None) -> tuple:
    """Load train/test data from the workflow artifact bundle."""
    bundle_file = Path(
        config.SPLIT_BUNDLE_FILE if bundle_file is None else bundle_file
    )
    extract_dir = Path(
        config.ARTIFACTS_DIR if extract_dir is None else extract_dir
    )
    if not bundle_file.exists():
        raise FileNotFoundError(f"Split artifact bundle not found: {bundle_file}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_file, "r") as archive:
        archive.extractall(extract_dir)
    train_df = pd.read_csv(extract_dir / "train.csv")
    test_df = pd.read_csv(extract_dir / "test.csv")
    return train_df, test_df


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def compute_classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Compute Accuracy, Precision, Recall, F1 and ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, np.asarray(y_proba).ravel())
        )
    return metrics


def save_metrics(metrics: dict, path=None) -> dict:
    """Persist evaluation metrics and return them."""
    target = Path(config.METRICS_FILE if path is None else path)
    save_json(metrics, target)
    return metrics


def load_metrics(path=None) -> dict:
    """Load persisted evaluation metrics (empty dict if unavailable)."""
    target = Path(config.METRICS_FILE if path is None else path)
    return load_json(target) or {}


# ---------------------------------------------------------------------------
# Experiment tracking: MLflow preferred, JSON fallback
# ---------------------------------------------------------------------------
def configure_mlflow():
    """Point MLflow at the project-local tracking store and return the URI."""
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        config.MLFLOW_TRACKING_DIR.resolve().as_uri(),
    )
    config.MLFLOW_TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    except Exception as error:  # pragma: no cover
        print("MLflow unavailable; continuing with JSON experiment logs:", error)
    return tracking_uri


def log_experiment(
    model_name: str,
    params: dict,
    metrics: dict,
    duration_seconds: float,
    run_name: str = None,
) -> dict:
    """Log a run to MLflow and mirror the summary in experiment_runs.json."""
    record = {
        "model_name": str(model_name),
        "params": {str(k): _json_default(v) for k, v in (params or {}).items()},
        "metrics": {str(k): float(v) for k, v in (metrics or {}).items()},
        "duration_seconds": float(duration_seconds),
        "timestamp": utc_timestamp(),
        "status": "json",
    }
    try:
        import mlflow

        configure_mlflow()
        run_label = run_name or f"predictive-maintenance-{model_name}"
        with mlflow.start_run(run_name=run_label) as run:
            mlflow.set_tag("model_name", str(model_name))
            mlflow.log_params(
                {key: _json_default(value) for key, value in record["params"].items()}
            )
            for metric_name, metric_value in record["metrics"].items():
                mlflow.log_metric(metric_name, metric_value)
            mlflow.log_metric("duration_seconds", record["duration_seconds"])
            record["status"] = "mlflow"
            record["run_id"] = run.info.run_id
    except Exception:
        pass

    existing = load_json(config.EXPERIMENT_RUNS_FILE) or []
    if not isinstance(existing, list):
        existing = []
    existing.append(record)
    save_json(existing, config.EXPERIMENT_RUNS_FILE)
    return record

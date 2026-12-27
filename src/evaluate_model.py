"""Model evaluation for the Predictive Maintenance project.

Loads the saved best model and the held-out test split, computes Accuracy,
Precision, Recall, F1 and ROC-AUC, and persists the metrics, confusion matrix
and feature importances for the deployment app.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

try:
    from src import config, predict, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, predict, utils


def evaluate() -> dict:
    """Evaluate the persisted best model on the test workflow artifact."""
    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model not found at {config.BEST_MODEL_PATH}. "
            "Run src/train_model.py first."
        )
    if not config.TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test artifact not found at {config.TEST_FILE}. "
            "Run src/prepare_data.py first."
        )

    model = predict.load_model()
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    test_dataframe = pd.read_csv(config.TEST_FILE)
    feature_columns = [
        column for column in config.FEATURE_COLUMNS if column in test_dataframe.columns
    ]
    X_test = test_dataframe[feature_columns].astype(float)
    y_test = test_dataframe[config.TARGET_COLUMN].astype(int).to_numpy()

    started = time.time()
    y_pred = model.predict(X_test).astype(int)
    y_proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.shape[1] > 1:
            y_proba = proba[:, 1]

    metrics = utils.compute_classification_metrics(
        y_true=y_test, y_pred=y_pred, y_proba=y_proba
    )
    evaluation_seconds = float(time.time() - started)

    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )

    importance = {}
    if hasattr(model, "feature_importances_"):
        values = list(model.feature_importances_)
        importance = {
            column: float(value) for column, value in zip(feature_columns, values)
        }
    elif hasattr(model, "coef_"):
        values = list(abs(model.coef_[0]))
        importance = {
            column: float(value) for column, value in zip(feature_columns, values)
        }
    importance = dict(
        sorted(importance.items(), key=lambda item: item[1], reverse=True)
    )

    report_payload = {
        "model_name": metadata.get("model_name") or type(model).__name__,
        "evaluated_at": utils.utc_timestamp(),
        "test_rows": int(len(y_test)),
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["normal_0", "faulty_1"],
            "matrix": matrix,
            "true_negative": int(matrix[0][0]),
            "false_positive": int(matrix[0][1]),
            "false_negative": int(matrix[1][0]),
            "true_positive": int(matrix[1][1]),
        },
        "classification_report": report,
        "feature_importance": importance,
        "evaluation_seconds": evaluation_seconds,
    }

    utils.save_metrics(metrics, config.METRICS_FILE)
    utils.save_json(report_payload, config.EVALUATION_REPORT_FILE)
    utils.save_json(importance, config.FEATURE_IMPORTANCE_FILE)

    utils.log_experiment(
        model_name=report_payload["model_name"],
        params=metadata.get("best_params", {}),
        metrics=metrics,
        duration_seconds=evaluation_seconds,
        run_name="test-set-evaluation",
    )
    return metrics


def main() -> dict:
    """Run evaluation and print the metrics."""
    metrics = evaluate()
    print(json.dumps(metrics, indent=2))
    print("Metrics saved to:", config.METRICS_FILE)
    print("Evaluation report saved to:", config.EVALUATION_REPORT_FILE)
    print("Feature importances saved to:", config.FEATURE_IMPORTANCE_FILE)
    return metrics


if __name__ == "__main__":
    main()

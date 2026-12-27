"""Model building, tuning and selection for Predictive Maintenance.

Loads the prepared training artifact, tunes every candidate classifier with
GridSearchCV, logs each parameter combination and candidate summary to MLflow
(and a local CSV/JSON mirror), selects the best estimator by cross-validated
ROC-AUC and saves it for the evaluation and deployment stages.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, __version__ as xgboost_version

try:
    from src import config, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, utils


def get_candidates() -> list:
    """Return the candidate classifiers and their hyperparameter grids."""
    return [
        {
            "name": "XGBoost",
            "estimator": XGBClassifier(
                random_state=config.RANDOM_STATE,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
            ),
            "params": config.MODELING_PARAMS["XGBoost"],
        },
        {
            "name": "RandomForest",
            "estimator": RandomForestClassifier(
                random_state=config.RANDOM_STATE, n_jobs=1
            ),
            "params": config.MODELING_PARAMS["RandomForest"],
        },
        {
            "name": "DecisionTree",
            "estimator": DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            "params": config.MODELING_PARAMS["DecisionTree"],
        },
        {
            "name": "AdaBoost",
            "estimator": AdaBoostClassifier(random_state=config.RANDOM_STATE),
            "params": config.MODELING_PARAMS["AdaBoost"],
        },
        {
            "name": "GradientBoosting",
            "estimator": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
            "params": config.MODELING_PARAMS["GradientBoosting"],
        },
        {
            "name": "Bagging",
            "estimator": BaggingClassifier(
                random_state=config.RANDOM_STATE, n_jobs=1
            ),
            "params": config.MODELING_PARAMS["Bagging"],
        },
    ]


def _to_jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _log_candidate_to_mlflow(
    model_name: str,
    rows: list,
    best_params: dict,
    best_score: float,
    best_std: float,
    duration: float,
):
    """Log every tuned combination and the candidate summary to MLflow."""
    try:
        import mlflow

        with mlflow.start_run(run_name=f"candidate-{model_name}") as parent:
            mlflow.set_tag("stage", "hyperparameter-tuning")
            mlflow.set_tag("model_name", model_name)
            mlflow.log_param("cv_folds", config.TUNING_CV_FOLDS)
            mlflow.log_param("scoring", config.TUNING_SCORING)
            mlflow.log_metric("search_duration_seconds", float(duration))

            for row in rows:
                with mlflow.start_run(
                    run_name=f"{model_name}-combo-{row['combo_id']}", nested=True
                ):
                    mlflow.log_params(
                        {
                            key: str(value)
                            for key, value in row["params"].items()
                        }
                    )
                    mlflow.log_metric("mean_test_score", row["mean_test_score"])
                    mlflow.log_metric("std_test_score", row["std_test_score"])
                    mlflow.log_metric("rank_test_score", row["rank_test_score"])

            mlflow.log_params(
                {
                    f"best__{key}": str(value)
                    for key, value in best_params.items()
                }
            )
            mlflow.log_metric("best_cv_score", float(best_score))
            mlflow.log_metric("best_cv_std", float(best_std))
            return parent.info.run_id
    except Exception as error:  # pragma: no cover
        print(f"MLflow logging skipped for {model_name}: {error}")
        return None


def _log_final_model_to_mlflow(
    best_name: str,
    best_score: float,
    best_params: dict,
    metadata: dict,
):
    try:
        import mlflow

        with mlflow.start_run(run_name="best-model-selection") as run:
            mlflow.set_tag("stage", "final-model-selection")
            mlflow.set_tag("model_name", best_name)
            mlflow.log_params(
                {
                    f"best__{key}": str(value)
                    for key, value in best_params.items()
                }
            )
            mlflow.log_metric("best_cv_score", float(best_score))
            mlflow.log_dict(metadata, "model_metadata.json")
            mlflow.log_artifact(str(config.TUNING_RESULTS_FILE), artifact_path="experiments")
            mlflow.log_artifact(str(config.MODEL_METADATA_FILE), artifact_path="model")
            mlflow.log_artifact(str(config.BEST_MODEL_PATH), artifact_path="model")
            if config.XGBOOST_NATIVE_PATH.exists():
                mlflow.log_artifact(
                    str(config.XGBOOST_NATIVE_PATH), artifact_path="model"
                )
            return run.info.run_id
    except Exception as error:  # pragma: no cover
        print("MLflow final model logging skipped:", error)
        return None


def train_and_tune(X, y, persist: bool = True) -> dict:
    """Tune all candidate models, choose the best one and save it."""
    utils.configure_mlflow()

    candidates = get_candidates()
    tuning_rows = []
    candidate_summary = []
    best_candidate = None

    for candidate in candidates:
        name = candidate["name"]
        search = GridSearchCV(
            estimator=candidate["estimator"],
            param_grid=candidate["params"],
            cv=config.TUNING_CV_FOLDS,
            scoring=config.TUNING_SCORING,
            n_jobs=-1,
            return_train_score=False,
            refit=True,
        )
        started = time.time()
        search.fit(X, y)
        duration = time.time() - started

        cv_results = search.cv_results_
        rows = []
        for index in range(len(cv_results["params"])):
            params = {
                key: _to_jsonable(value)
                for key, value in cv_results["params"][index].items()
            }
            row = {
                "model_name": name,
                "combo_id": index + 1,
                "rank_test_score": int(cv_results["rank_test_score"][index]),
                "mean_test_score": float(cv_results["mean_test_score"][index]),
                "std_test_score": float(cv_results["std_test_score"][index]),
                "params": params,
                "params_json": json.dumps(params, sort_keys=True),
                "search_duration_seconds": float(duration),
            }
            rows.append(row)
            tuning_rows.append(row)

        best_index = int(search.best_index_)
        best_score = float(search.best_score_)
        best_std = float(cv_results["std_test_score"][best_index])
        best_params = dict(search.best_params_)
        run_id = _log_candidate_to_mlflow(
            name, rows, best_params, best_score, best_std, duration
        )

        summary = {
            "model_name": name,
            "best_cv_score": best_score,
            "best_cv_std": best_std,
            "best_params": best_params,
            "combinations_tested": int(len(rows)),
            "search_duration_seconds": float(duration),
            "mlflow_run_id": run_id,
        }
        candidate_summary.append(summary)

        if best_candidate is None or best_score > best_candidate["best_cv_score"] + 1e-12:
            best_candidate = {
                **summary,
                "estimator": search.best_estimator_,
            }

    if best_candidate is None:
        raise RuntimeError("No candidate model was successfully tuned.")

    # Log every tuned parameter combination in a tabular mirror.
    flat_rows = []
    for row in tuning_rows:
        flat = {
            "model_name": row["model_name"],
            "combo_id": row["combo_id"],
            "rank_test_score": row["rank_test_score"],
            "mean_test_score": row["mean_test_score"],
            "std_test_score": row["std_test_score"],
            "params_json": row["params_json"],
        }
        for key, value in row["params"].items():
            flat[f"param_{key}"] = value
        flat_rows.append(flat)
    tuning_dataframe = pd.DataFrame(flat_rows).sort_values(
        ["mean_test_score", "model_name"], ascending=[False, True]
    )
    config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_dataframe.to_csv(config.TUNING_RESULTS_FILE, index=False)

    best_estimator = best_candidate.pop("estimator")
    best_name = best_candidate["model_name"]

    if persist:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_estimator, config.BEST_MODEL_PATH)

        # Remove a stale native model file if the winner is not XGBoost.
        if config.XGBOOST_NATIVE_PATH.exists():
            config.XGBOOST_NATIVE_PATH.unlink()
        if best_name == "XGBoost":
            best_estimator.save_model(str(config.XGBOOST_NATIVE_PATH))

        metadata = {
            "model_name": best_name,
            "best_params": best_candidate["best_params"],
            "best_cv_score": best_candidate["best_cv_score"],
            "best_cv_std": best_candidate["best_cv_std"],
            "scoring": config.TUNING_SCORING,
            "cv_folds": config.TUNING_CV_FOLDS,
            "feature_columns": [
                column for column in config.FEATURE_COLUMNS if column in X.columns
            ],
            "target_column": config.TARGET_COLUMN,
            "training_rows": int(len(X)),
            "combinations_tested_total": int(len(tuning_rows)),
            "sklearn_version": sklearn.__version__,
            "xgboost_version": xgboost_version,
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "candidate_summary": candidate_summary,
        }
        utils.save_json(metadata, config.MODEL_METADATA_FILE)

        final_run_id = _log_final_model_to_mlflow(
            best_name,
            best_candidate["best_cv_score"],
            best_candidate["best_params"],
            metadata,
        )
        best_candidate["mlflow_final_run_id"] = final_run_id

    experiment_log = {
        "experiment_name": config.MLFLOW_EXPERIMENT_NAME,
        "tracking_uri": config.MLFLOW_TRACKING_DIR.resolve().as_uri(),
        "best_model": {
            key: value
            for key, value in best_candidate.items()
            if key != "estimator"
        },
        "candidates": candidate_summary,
        "total_combinations_tested": int(len(tuning_rows)),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    utils.save_json(experiment_log, config.EXPERIMENT_RUNS_FILE)

    best_candidate["estimator"] = best_estimator
    candidate_summary_df = pd.DataFrame(candidate_summary).sort_values(
        "best_cv_score", ascending=False
    )
    return {
        "best_candidate": best_candidate,
        "candidate_summary": candidate_summary_df,
        "tuning_results": tuning_dataframe,
        "metadata": metadata if persist else None,
    }


def load_training_artifact() -> tuple:
    """Load the training split from the workflow artifact bundle.

    The split bundle is the packaged form of the ``train-test-splits`` GitHub
    Actions artifact. If the bundle is unavailable, the extracted
    ``artifacts/train.csv`` file is used instead.
    """
    if config.SPLIT_BUNDLE_FILE.exists():
        train_dataframe, _ = utils.load_split_bundle()
        return train_dataframe, "artifacts/train-test-splits.zip"
    if not config.TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training artifact not found at {config.TRAIN_FILE}. "
            "Run src/prepare_data.py first."
        )
    return pd.read_csv(config.TRAIN_FILE), "artifacts/train.csv"


def main() -> dict:
    """Train and tune models from the prepared workflow artifacts."""
    train_dataframe, artifact_source = load_training_artifact()
    print("Training data loaded from workflow artifact:", artifact_source)
    feature_columns = [
        column for column in config.FEATURE_COLUMNS if column in train_dataframe.columns
    ]
    X = train_dataframe[feature_columns].astype(float)
    y = train_dataframe[config.TARGET_COLUMN].astype(int)

    result = train_and_tune(X, y, persist=True)
    print("\nCandidate model summary (sorted by CV ROC-AUC):")
    print(result["candidate_summary"].to_string(index=False))
    print("\nTop tuned parameter combinations:")
    print(
        result["tuning_results"]
        .head(10)[
            ["model_name", "rank_test_score", "mean_test_score", "std_test_score", "params_json"]
        ]
        .to_string(index=False)
    )
    best = result["best_candidate"]
    print("\nBest model:", best["model_name"])
    print("Best cross-validation ROC-AUC:", round(best["best_cv_score"], 4))
    print("Best parameters:", best["best_params"])
    print("Total parameter combinations tuned:", len(result["tuning_results"]))
    print("Tuning log saved to:", config.TUNING_RESULTS_FILE)
    print("Best model saved to:", config.BEST_MODEL_PATH)
    if config.XGBOOST_NATIVE_PATH.exists():
        print("Portable XGBoost model saved to:", config.XGBOOST_NATIVE_PATH)
    print("Model metadata saved to:", config.MODEL_METADATA_FILE)
    return result


if __name__ == "__main__":
    main()

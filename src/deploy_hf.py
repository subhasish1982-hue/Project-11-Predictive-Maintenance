"""Publish the trained model and interactive demo to Hugging Face.

Hugging Face hosts two free, public artifacts for this project:

* Model repository - trained model files, metrics, metadata and a model card.
* Static Space - a browser-side engine health demo that runs the XGBoost trees
  directly in JavaScript, with no paid compute required.

The Streamlit application remains the primary deployment, packaged with the
Dockerfile and deployable locally, on any container host or on Streamlit
Community Cloud.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from src import config, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, utils


STATIC_README = """---
title: Predictive Maintenance Demo
colorFrom: blue
colorTo: green
sdk: static
pinned: false
---

# Predictive Maintenance - Engine Health Monitor

Interactive browser demo of the trained engine condition classifier. Enter six
sensor readings and the page computes the failure probability directly in
JavaScript from the exported XGBoost trees.

The Streamlit version of the same application is available in the companion
GitHub repository and is packaged as a Docker image for deployment.
"""


def _get_token(token=None) -> str:
    return (token or os.environ.get("HF_TOKEN", "")).strip()


def _public_urls(repo_id: str, static_space: bool = False) -> dict:
    slug = repo_id.replace("/", "-").replace("_", "-").lower()
    host = (
        f"{slug}.static.hf.space" if static_space else f"{slug}.hf.space"
    )
    return {
        "hf_url": f"https://huggingface.co/{repo_id}",
        "space_url": f"https://huggingface.co/spaces/{repo_id}",
        "app_url": f"https://{host}",
    }


def _create_repo(api, repo_id: str, repo_type: str, space_sdk: str = None):
    kwargs = {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "private": False,
        "exist_ok": True,
    }
    if space_sdk is not None:
        kwargs["space_sdk"] = space_sdk
    api.create_repo(**kwargs)


# ---------------------------------------------------------------------------
# Model repository (model registry + model card)
# ---------------------------------------------------------------------------
def build_model_card(metadata: dict, metrics: dict, report: dict) -> str:
    """Create a model card with metrics, usage and training details."""
    metric_rows = "\n".join(
        [
            f"| {name} | {metrics.get(key, 0.0):.4f} |"
            for name, key in [
                ("Accuracy", "accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1-score", "f1"),
                ("ROC-AUC", "roc_auc"),
            ]
        ]
    )
    params = metadata.get("best_params", {})
    params_text = ", ".join(f"`{key}={value}`" for key, value in params.items())
    feature_rows = "\n".join(
        [
            f"| {column} | {config.FEATURE_DISPLAY_NAMES.get(column, column)} | "
            f"{config.FEATURE_UNITS.get(column, '')} |"
            for column in config.FEATURE_COLUMNS
        ]
    )
    importance = report.get("feature_importance", {})
    importance_rows = "\n".join(
        [
            f"| {key} | {value:.4f} |"
            for key, value in sorted(
                importance.items(), key=lambda item: item[1], reverse=True
            )
        ]
    )
    return f"""---
license: mit
language:
  - en
library_name: xgboost
tags:
  - predictive-maintenance
  - tabular-classification
  - xgboost
  - mlops
metrics:
  - accuracy
  - f1
  - roc_auc
---

# Predictive Maintenance - Engine Condition Classifier

## Model summary

- **Algorithm:** {metadata.get("model_name", "XGBoost")} classifier
- **Task:** Binary classification - `0` = normal operation, `1` = maintenance required
- **Selection metric:** {metadata.get("scoring", "roc_auc")} ({metadata.get("cv_folds", 3)}-fold cross-validation)
- **Best CV ROC-AUC:** {metadata.get("best_cv_score", 0.0):.4f}
- **Best parameters:** {params_text}
- **Training rows:** {metadata.get("training_rows", 0):,}
- **Combinations tuned:** {metadata.get("combinations_tested_total", 0)}
- **Trained at:** {metadata.get("trained_at", "")}

## Held-out test metrics

| Metric | Value |
|---|---:|
{metric_rows}

## Features

| Column | Description | Unit |
|---|---|---|
{feature_rows}

## Feature importance

| Feature | Importance |
|---|---:|
{importance_rows}

## Usage

```python
import joblib
import pandas as pd

model = joblib.load("best_model.pkl")
features = pd.DataFrame([{{
    "engine_rpm": 746.0,
    "lub_oil_pressure": 3.16,
    "fuel_pressure": 6.20,
    "coolant_pressure": 2.17,
    "lub_oil_temp": 76.82,
    "coolant_temp": 78.35,
}}])
probability = float(model.predict_proba(features)[:, 1][0])
prediction = int(probability >= 0.5)
print(prediction, probability)
```

The portable XGBoost JSON format (`best_model.json`) can also be loaded with
`xgboost.XGBClassifier().load_model("best_model.json")`.

## Files

- `best_model.pkl` - joblib model used by the Streamlit application.
- `best_model.json` - native XGBoost model file.
- `model_metadata.json` - selected hyperparameters and training summary.
- `metrics.json` - test-set Accuracy, Precision, Recall, F1 and ROC-AUC.
- `evaluation_report.json` - confusion matrix, classification report and importances.
- `feature_importance.json` - ranked feature importance values.

## Links

- GitHub repository: {config.GITHUB_REPO_URL}
- Interactive browser demo: https://huggingface.co/spaces/{config.HF_SPACE_ID}
- Streamlit application: run `streamlit run app.py` from the GitHub repository
  or deploy it with the included Dockerfile / Streamlit Community Cloud.
"""


def publish_model_repo(
    model_repo_id: str = None, token: str = None
) -> dict:
    """Upload model artifacts and model card to the Hugging Face model repo."""
    token = _get_token(token)
    model_repo_id = model_repo_id or os.environ.get(
        "HF_MODEL_REPO_ID", config.HF_MODEL_REPO_ID
    )
    if not token:
        return {
            "published": False,
            "reason": "missing_token",
            "model_repo_id": model_repo_id,
            **_public_urls(model_repo_id),
        }
    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Best model not found: {config.BEST_MODEL_PATH}")

    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    metrics = utils.load_json(config.METRICS_FILE) or {}
    report = utils.load_json(config.EVALUATION_REPORT_FILE) or {}

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    _create_repo(api, model_repo_id, repo_type="model")

    with tempfile.TemporaryDirectory() as temporary_directory:
        stage = Path(temporary_directory) / "model"
        stage.mkdir(parents=True, exist_ok=True)
        for relative_path in [
            "models/best_model.pkl",
            "models/best_model.json",
            "models/model_metadata.json",
            "models/metrics.json",
            "models/evaluation_report.json",
            "models/feature_importance.json",
        ]:
            source = config.PROJECT_ROOT / relative_path
            if source.exists():
                shutil.copy2(source, stage / source.name)
        (stage / "README.md").write_text(
            build_model_card(metadata, metrics, report), encoding="utf-8"
        )
        api.upload_folder(
            repo_id=model_repo_id,
            repo_type="model",
            folder_path=str(stage),
            commit_message="Publish predictive maintenance model artifacts and model card",
        )

    urls = _public_urls(model_repo_id)
    return {
        "published": True,
        "model_repo_id": model_repo_id,
        "hf_url": urls["hf_url"],
        "uploaded_at": utils.utc_timestamp(),
    }


# ---------------------------------------------------------------------------
# Static Space (interactive browser demo)
# ---------------------------------------------------------------------------
def build_static_metadata() -> dict:
    """Create metadata.json consumed by the static JavaScript demo."""
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    metrics = utils.load_json(config.METRICS_FILE) or {}
    report = utils.load_json(config.EVALUATION_REPORT_FILE) or {}
    importance = report.get("feature_importance") or {}

    features = []
    for column in config.FEATURE_COLUMNS:
        bounds = config.INPUT_RANGES[column]
        features.append(
            {
                "key": column,
                "label": config.FEATURE_DISPLAY_NAMES.get(column, column),
                "unit": config.FEATURE_UNITS.get(column, ""),
                "min": float(bounds["min"]),
                "max": float(bounds["max"]),
                "step": float(bounds["step"]),
                "default_value": float(bounds["default"]),
            }
        )

    importance_items = [
        {
            "key": key,
            "label": config.FEATURE_DISPLAY_NAMES.get(key, key),
            "importance": float(value),
        }
        for key, value in sorted(
            importance.items(), key=lambda item: item[1], reverse=True
        )
    ]

    return {
        "model_name": metadata.get("model_name", "XGBoost"),
        "features": features,
        "risk_high": float(config.RISK_HIGH_THRESHOLD),
        "risk_moderate": float(config.RISK_MODERATE_THRESHOLD),
        "metrics": metrics,
        "feature_importance": importance_items,
        "best_cv_score": float(metadata.get("best_cv_score", 0.0)),
        "best_params": metadata.get("best_params", {}),
        "training_rows": int(metadata.get("training_rows", 0)),
        "github_url": config.GITHUB_REPO_URL,
    }


def build_static_payload(stage_dir) -> Path:
    """Copy the static site template, model JSON and metadata to a stage."""
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    template_dir = config.PROJECT_ROOT / "static_space"
    for filename in ["index.html", "style.css", "app.js"]:
        source = template_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Static Space asset missing: {source}")
        shutil.copy2(source, stage_dir / filename)

    shutil.copy2(config.XGBOOST_NATIVE_PATH, stage_dir / "model.json")
    (stage_dir / "metadata.json").write_text(
        json.dumps(build_static_metadata(), indent=2),
        encoding="utf-8",
    )
    (stage_dir / "README.md").write_text(STATIC_README, encoding="utf-8")
    return stage_dir


def deploy_static_space(space_id: str = None, token: str = None) -> dict:
    """Upload the static interactive demo to a Hugging Face Space."""
    token = _get_token(token)
    space_id = space_id or os.environ.get("HF_SPACE_ID", config.HF_SPACE_ID)
    if not token:
        return {
            "deployed": False,
            "reason": "missing_token",
            "space_id": space_id,
            **_public_urls(space_id, static_space=True),
        }

    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    if metadata.get("model_name") != "XGBoost" or not config.XGBOOST_NATIVE_PATH.exists():
        return {
            "deployed": False,
            "reason": "static_demo_requires_xgboost_json",
            "space_id": space_id,
            **_public_urls(space_id, static_space=True),
        }

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    _create_repo(api, space_id, repo_type="space", space_sdk="static")
    with tempfile.TemporaryDirectory() as temporary_directory:
        stage = build_static_payload(Path(temporary_directory) / "space")
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(stage),
            commit_message="Deploy interactive predictive maintenance demo",
        )

    urls = _public_urls(space_id, static_space=True)
    return {
        "deployed": True,
        "space_id": space_id,
        "space_url": urls["space_url"],
        "app_url": urls["app_url"],
        "uploaded_at": utils.utc_timestamp(),
    }


def deploy_all(token: str = None) -> dict:
    """Publish model repository and static demo; skip cleanly without token."""
    token = _get_token(token)
    if not token:
        print(
            "HF_TOKEN is not set. Skipping Hugging Face model and Space publishing. "
            "Add HF_TOKEN to Colab Secrets, the environment or GitHub Actions secrets."
        )
        return {
            "published": False,
            "reason": "missing_token",
            "model_repo": publish_model_repo(token=""),
            "static_space": deploy_static_space(token=""),
        }
    model_result = publish_model_repo(token=token)
    space_result = deploy_static_space(token=token)
    return {
        "published": bool(model_result.get("published")),
        "model_repo": model_result,
        "static_space": space_result,
    }


def main() -> dict:
    """Entry point used by GitHub Actions and standalone execution."""
    result = deploy_all()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()

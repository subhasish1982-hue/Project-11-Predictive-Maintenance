"""Prediction service for the Predictive Maintenance project.

Loads the persisted best model, converts raw sensor readings into a
model-ready pandas DataFrame and returns the failure prediction, probability,
risk tier and maintenance recommendation.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

try:
    from src import config, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, utils


def load_model(path=None):
    """Load the best model.

    XGBoost models are loaded from the portable native JSON format when it is
    available; all other estimators (and a fallback) are loaded from the
    joblib pickle saved by the training stage.
    """
    model_path = Path(config.BEST_MODEL_PATH if path is None else path)
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}

    if (
        model_path == config.BEST_MODEL_PATH
        and metadata.get("model_name") == "XGBoost"
        and config.XGBOOST_NATIVE_PATH.exists()
    ):
        try:
            from xgboost import XGBClassifier

            model = XGBClassifier()
            model.load_model(str(config.XGBOOST_NATIVE_PATH))
            return model
        except Exception:
            pass

    return joblib.load(model_path)


def model_display_name(model=None) -> str:
    """Return the trained algorithm name from metadata or model class."""
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    return metadata.get("model_name") or type(model).__name__


def build_input_dataframe(raw_features: dict) -> pd.DataFrame:
    """Convert a dictionary of sensor readings into a one-row DataFrame."""
    missing = [
        column for column in config.FEATURE_COLUMNS if column not in raw_features
    ]
    if missing:
        raise ValueError(f"Missing required sensor readings: {missing}")
    row = {
        column: float(raw_features[column])
        for column in config.FEATURE_COLUMNS
    }
    return pd.DataFrame([row], columns=config.FEATURE_COLUMNS)


def risk_tier(probability: float) -> str:
    """Map a failure probability to a maintenance risk tier."""
    if probability >= config.RISK_HIGH_THRESHOLD:
        return "High"
    if probability >= config.RISK_MODERATE_THRESHOLD:
        return "Moderate"
    return "Low"


def predict(raw_features: dict, model=None) -> dict:
    """Predict engine condition and failure probability for one record."""
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    model = model if model is not None else load_model()
    input_dataframe = build_input_dataframe(raw_features)

    probabilities = model.predict_proba(input_dataframe)
    if probabilities.shape[1] > 1:
        probability = float(probabilities[0][1])
    else:
        probability = float(probabilities[0][0])

    prediction = int(probability >= 0.5)
    tier = risk_tier(probability)
    if prediction == 1:
        label = "Maintenance Required (Faulty Engine Condition)"
        recommendation = (
            "Schedule an inspection of engine speed, fuel pressure and "
            "lubrication/cooling parameters before the next operating cycle."
        )
    else:
        label = "Normal Operation"
        if tier == "Moderate":
            recommendation = (
                "No immediate failure predicted, but the engine is close to the "
                "decision threshold. Monitor the next readings and re-check soon."
            )
        else:
            recommendation = (
                "Continue normal operation and routine sensor-based monitoring."
            )

    return {
        "prediction": prediction,
        "label": label,
        "probability": probability,
        "risk_level": tier,
        "recommendation": recommendation,
        "model_name": metadata.get("model_name") or type(model).__name__,
        "input": input_dataframe.iloc[0].to_dict(),
    }

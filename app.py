"""Streamlit application for Predictive Maintenance.

The app loads the model committed to the repository, collects six engine
sensor inputs, stores them in a pandas DataFrame, returns a failure prediction
with probability/risk tier and displays the saved model evaluation metrics.
"""

import pandas as pd
import streamlit as st

try:
    from src import config, predict, utils
except ImportError:  # pragma: no cover - fallback if imported as top-level
    import config
    import predict
    import utils

st.set_page_config(
    page_title="Predictive Maintenance | Engine Health",
    layout="wide",
)


@st.cache_resource
def load_model_artifacts():
    """Load and cache the trained model and evaluation artifacts."""
    model = predict.load_model()
    metrics = utils.load_metrics() or {}
    metadata = utils.load_json(config.MODEL_METADATA_FILE) or {}
    report = utils.load_json(config.EVALUATION_REPORT_FILE) or {}
    importance = (
        report.get("feature_importance")
        or utils.load_json(config.FEATURE_IMPORTANCE_FILE)
        or {}
    )
    return model, metrics, metadata, importance


def collect_inputs() -> dict:
    """Collect engine sensor readings from the sidebar widgets."""
    st.sidebar.title("Engine Sensors")
    st.sidebar.caption("Adjust the sensor readings and review the predicted risk.")
    inputs = {}
    for column in config.FEATURE_COLUMNS:
        bounds = config.INPUT_RANGES[column]
        display_name = config.FEATURE_DISPLAY_NAMES.get(column, column)
        unit = config.FEATURE_UNITS.get(column, "")
        decimals = 0 if float(bounds["step"]) >= 1.0 else 2
        label = f"{display_name} ({unit})"
        inputs[column] = float(
            st.sidebar.number_input(
                label=label,
                min_value=float(bounds["min"]),
                max_value=float(bounds["max"]),
                value=float(bounds["default"]),
                step=float(bounds["step"]),
                format=f"%.{decimals}f",
            )
        )
    return inputs


def main() -> None:
    st.title("Predictive Maintenance - Engine Health Monitor")
    st.markdown(
        "Enter the engine sensor readings to estimate whether the engine is "
        "operating normally or requires maintenance. The prediction is produced "
        "by the trained classifier stored in `models/best_model.pkl`."
    )

    try:
        model, metrics, metadata, importance = load_model_artifacts()
    except Exception as error:
        st.error(
            "The trained model could not be loaded. Ensure `models/best_model.pkl` "
            f"and the model metadata exist in the repository. Details: {error}"
        )
        st.stop()

    inputs = collect_inputs()
    input_dataframe = predict.build_input_dataframe(inputs)

    st.subheader("Selected sensor readings")
    display_frame = input_dataframe.rename(
        columns=config.FEATURE_DISPLAY_NAMES
    ).copy()
    st.dataframe(display_frame, use_container_width=True)

    try:
        result = predict.predict(inputs, model=model)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    left, right = st.columns([1.15, 1.0])

    with left:
        st.subheader("Prediction result")
        if result["prediction"] == 1:
            st.error(result["label"])
        else:
            st.success(result["label"])

        col1, col2, col3 = st.columns(3)
        col1.metric("Failure probability", f"{result['probability']:.1%}")
        col2.metric("Risk tier", result["risk_level"])
        col3.metric(
            "Predicted class",
            "1 - Maintenance" if result["prediction"] == 1 else "0 - Normal",
        )
        st.progress(min(max(int(round(result["probability"] * 100)), 0), 100))

        st.markdown("**Recommended action**")
        st.info(result["recommendation"])

        st.markdown("**Model information**")
        best_params = metadata.get("best_params", {})
        st.write(
            {
                "Model": result["model_name"],
                "Cross-validation ROC-AUC": round(
                    float(metadata.get("best_cv_score", 0.0)), 4
                ),
                "Best parameters": best_params,
            }
        )

    with right:
        st.subheader("Model performance on held-out test set")
        if metrics:
            metric_columns = st.columns(3)
            items = [
                ("Accuracy", metrics.get("accuracy")),
                ("Precision", metrics.get("precision")),
                ("Recall", metrics.get("recall")),
                ("F1-score", metrics.get("f1")),
                ("ROC-AUC", metrics.get("roc_auc")),
            ]
            for position, (name, value) in enumerate(items):
                if value is not None:
                    metric_columns[position % 3].metric(name, f"{value:.3f}")
        else:
            st.info("Evaluation metrics are not available yet.")

        st.subheader("Feature importance")
        if importance:
            importance_frame = pd.DataFrame(
                {
                    "Feature": [
                        config.FEATURE_DISPLAY_NAMES.get(key, key)
                        for key in importance
                    ],
                    "Importance": list(importance.values()),
                }
            ).set_index("Feature")
            st.bar_chart(importance_frame)
        else:
            st.info("Feature importances are not available for this model.")

    if result["prediction"] == 1:
        st.warning(
            "Proactive maintenance alert: schedule inspection before the next "
            "operating cycle to reduce breakdown risk and unplanned downtime."
        )
    else:
        st.caption(
            "This decision-support output complements, and does not replace, "
            "qualified maintenance inspection."
        )


if __name__ == "__main__":
    main()

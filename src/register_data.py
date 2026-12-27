"""Dataset registration for the Predictive Maintenance project.

The module loads ``data/engine_data.csv``, validates that every expected raw
sensor column is present and numeric, checks the binary target, builds a
dataset summary and writes ``artifacts/dataset_summary.json``.
"""

import json
import sys
from pathlib import Path

import pandas as pd

try:
    from src import config, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, utils


def register_dataset(data_file=None) -> dict:
    """Validate the raw dataset and persist its summary."""
    data_path = Path(config.DATA_FILE if data_file is None else data_file)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at '{data_path}'")

    dataframe = pd.read_csv(data_path)

    if dataframe.shape[0] == 0 or dataframe.shape[1] == 0:
        raise ValueError("Dataset registration failed: the dataset is empty.")

    duplicate_columns = [
        column
        for column in dataframe.columns
        if list(dataframe.columns).count(column) > 1
    ]
    if duplicate_columns:
        raise ValueError(f"Duplicate columns detected: {duplicate_columns}")

    missing_columns = [
        column
        for column in config.EXPECTED_COLUMNS
        if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing expected columns in dataset: {missing_columns}")

    non_numeric_columns = [
        column
        for column in config.EXPECTED_COLUMNS
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]
    if non_numeric_columns:
        raise ValueError(
            f"Expected numeric columns but found non-numeric dtypes: {non_numeric_columns}"
        )

    target_values = set(
        pd.to_numeric(dataframe[config.RAW_TARGET_COLUMN], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    if not target_values.issubset({config.NORMAL_LABEL, config.FAILURE_LABEL}):
        raise ValueError(
            f"Target column '{config.RAW_TARGET_COLUMN}' must be binary 0/1; found {sorted(target_values)}."
        )

    summary = utils.get_dataset_summary(dataframe)
    summary["missing_columns"] = missing_columns
    summary["extra_columns"] = [
        column
        for column in dataframe.columns
        if column not in config.EXPECTED_COLUMNS
    ]
    summary["unwanted_columns_present"] = [
        column
        for column in config.UNWANTED_COLUMNS
        if column in dataframe.columns
    ]
    summary["validation"] = {
        "status": "PASSED",
        "expected_columns_present": True,
        "all_columns_numeric": True,
        "binary_target": True,
        "zero_missing_values": bool(int(dataframe.isna().sum().sum()) == 0),
        "registered_at": utils.utc_timestamp(),
    }

    utils.save_json(summary, config.DATASET_SUMMARY_FILE)
    return summary


def main() -> dict:
    """Run data registration and print the summary."""
    summary = register_dataset()
    printable = {key: value for key, value in summary.items() if key != "feature_names"}
    print(json.dumps(printable, indent=2))
    print("Dataset registration completed successfully.")
    print("Summary saved to:", config.DATASET_SUMMARY_FILE)
    return summary


if __name__ == "__main__":
    main()

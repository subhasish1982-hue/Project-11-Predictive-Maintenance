"""Data preparation for the Predictive Maintenance project.

Loads the dataset from ``data/engine_data.csv``, renames sensor columns,
removes unwanted/constant columns, handles missing values and duplicates,
creates a stratified train/test split and writes both the local split files
and the ``train-test-splits`` workflow artifact bundle.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src import config, utils
except ImportError:  # pragma: no cover - plain script fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config, utils


def prepare_data(data_file=None) -> tuple:
    """Clean the raw data, split it and persist train/test artifacts."""
    data_path = Path(config.DATA_FILE if data_file is None else data_file)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at '{data_path}'")

    raw = pd.read_csv(data_path)
    missing_columns = [
        column for column in config.EXPECTED_COLUMNS if column not in raw.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    rows_raw = int(len(raw))
    dataframe = utils.normalize_column_names(raw)

    # Drop identifier / leakage / unwanted columns if present.
    present_unwanted = [
        column for column in config.UNWANTED_COLUMNS if column in dataframe.columns
    ]
    dataframe = dataframe.drop(columns=present_unwanted)

    # Coerce sensor and target values to numeric; invalid text becomes NaN.
    for column in config.FEATURE_COLUMNS + [config.TARGET_COLUMN]:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    # Remove rows that have no target label.
    rows_missing_target = int(dataframe[config.TARGET_COLUMN].isna().sum())
    dataframe = dataframe.dropna(subset=[config.TARGET_COLUMN]).copy()
    dataframe[config.TARGET_COLUMN] = dataframe[config.TARGET_COLUMN].astype(int)
    dataframe[config.FEATURE_COLUMNS] = dataframe[config.FEATURE_COLUMNS].astype(float)

    # Impute missing sensor readings with the training-safe column median.
    missing_before = {
        column: int(dataframe[column].isna().sum())
        for column in config.FEATURE_COLUMNS
    }
    medians = {
        column: float(dataframe[column].median())
        for column in config.FEATURE_COLUMNS
    }
    for column, median_value in medians.items():
        if missing_before[column] > 0:
            dataframe[column] = dataframe[column].fillna(median_value)

    # Remove duplicate records.
    duplicate_rows = int(dataframe.duplicated().sum())
    dataframe = dataframe.drop_duplicates().reset_index(drop=True)

    # Remove constant feature columns (zero variance, no predictive value).
    constant_columns = [
        column
        for column in config.FEATURE_COLUMNS
        if dataframe[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        dataframe = dataframe.drop(columns=constant_columns)

    feature_columns = [
        column
        for column in config.FEATURE_COLUMNS
        if column in dataframe.columns
    ]
    final_columns = feature_columns + [config.TARGET_COLUMN]
    dataframe = dataframe[final_columns]
    rows_clean = int(len(dataframe))

    target = dataframe[config.TARGET_COLUMN]
    if target.nunique() < 2:
        raise ValueError(
            "Target column must contain at least two classes before splitting."
        )

    train_features, test_features, train_target, test_target = train_test_split(
        dataframe[feature_columns],
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target,
    )

    train_dataframe = train_features.copy()
    train_dataframe[config.TARGET_COLUMN] = train_target.astype(int).values
    test_dataframe = test_features.copy()
    test_dataframe[config.TARGET_COLUMN] = test_target.astype(int).values

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_dataframe.to_csv(config.TRAIN_FILE, index=False)
    test_dataframe.to_csv(config.TEST_FILE, index=False)

    preparation_report = {
        "rows_raw": rows_raw,
        "rows_clean": rows_clean,
        "rows_removed": rows_raw - rows_clean,
        "rows_missing_target_removed": rows_missing_target,
        "duplicate_rows_removed": duplicate_rows,
        "renamed_columns": config.RAW_COLUMN_RENAMES,
        "dropped_unwanted_columns": present_unwanted,
        "constant_columns_removed": constant_columns,
        "missing_values_before_imputation": missing_before,
        "imputation_medians": medians,
        "missing_values_after_imputation": {
            column: int(dataframe[column].isna().sum())
            for column in feature_columns
        },
        "outlier_policy": (
            "Outlying sensor readings are retained because extreme values carry "
            "fault signatures and removing them would hide failure patterns."
        ),
        "feature_columns": feature_columns,
        "target_column": config.TARGET_COLUMN,
        "prepared_at": utils.utc_timestamp(),
    }
    split_summary = {
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "stratified": True,
        "train_rows": int(len(train_dataframe)),
        "test_rows": int(len(test_dataframe)),
        "train_class_distribution": {
            str(k): int(v)
            for k, v in train_dataframe[config.TARGET_COLUMN]
            .value_counts()
            .sort_index()
            .items()
        },
        "test_class_distribution": {
            str(k): int(v)
            for k, v in test_dataframe[config.TARGET_COLUMN]
            .value_counts()
            .sort_index()
            .items()
        },
        "feature_columns": feature_columns,
        "target_column": config.TARGET_COLUMN,
        "train_file": str(config.TRAIN_FILE),
        "test_file": str(config.TEST_FILE),
    }

    utils.save_json(preparation_report, config.PREPARATION_REPORT_FILE)
    utils.save_json(split_summary, config.SPLIT_SUMMARY_FILE)
    utils.create_split_bundle(config.TRAIN_FILE, config.TEST_FILE, config.SPLIT_BUNDLE_FILE)

    return train_dataframe, test_dataframe


def main() -> tuple:
    """Run data preparation and print split shapes."""
    train_dataframe, test_dataframe = prepare_data()
    print(f"Raw rows loaded and cleaned: {len(train_dataframe) + len(test_dataframe)}")
    print(f"Train shape: {train_dataframe.shape}")
    print(f"Test shape: {test_dataframe.shape}")
    print(
        "Train target distribution:",
        train_dataframe[config.TARGET_COLUMN].value_counts().sort_index().to_dict(),
    )
    print(
        "Test target distribution:",
        test_dataframe[config.TARGET_COLUMN].value_counts().sort_index().to_dict(),
    )
    print(f"Train artifact saved to: {config.TRAIN_FILE}")
    print(f"Test artifact saved to: {config.TEST_FILE}")
    print(f"Workflow artifact bundle saved to: {config.SPLIT_BUNDLE_FILE}")
    return train_dataframe, test_dataframe


if __name__ == "__main__":
    main()

"""
Reusable preprocessing pipelines for regression models.

Combines feature engineering, missing value imputation,
categorical encoding, and optional numerical scaling.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from src.features import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

TARGET = "SalePrice"


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build an unfitted preprocessing pipeline."""

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        )
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                make_column_selector(
                    dtype_include=np.number
                )
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(
                    dtype_exclude=np.number
                )
            )
        ],
        remainder="drop"
    )

    preprocessor = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    engineer_features,
                    validate=False
                )
            ),
            (
                "column_transformer",
                column_transformer
            )
        ]
    )

    return preprocessor


def main() -> None:
    """Verify preprocessing using training data only."""

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    engineered = engineer_features(X)

    print("=" * 50)
    print("FEATURE ENGINEERING")
    print("=" * 50)

    print(f"Original input shape: {X.shape}")
    print(f"Engineered input shape: {engineered.shape}")

    new_features = [
        column
        for column in engineered.columns
        if column not in X.columns
    ]

    print("\nNew features:")
    for feature in new_features:
        print(f"  - {feature}")

    preprocessor = build_preprocessor(
        scale_numeric=True
    )

    X_processed = preprocessor.fit_transform(X)

    feature_names = (
        preprocessor
        .named_steps["column_transformer"]
        .get_feature_names_out()
    )

    print("\n" + "=" * 50)
    print("PREPROCESSING RESULTS")
    print("=" * 50)

    print(f"Processed shape: {X_processed.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Missing values: {np.isnan(X_processed).sum()}")
    print(f"All values finite: {np.isfinite(X_processed).all()}")

    print("\nFirst 15 processed features:")

    for name in feature_names[:15]:
        print(f"  - {name}")

    if not np.isfinite(X_processed).all():
        raise ValueError(
            "Non-finite values found after preprocessing."
        )

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()

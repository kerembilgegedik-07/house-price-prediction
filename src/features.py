"""
Domain-specific feature engineering for house price prediction.

Handles structural missing values and creates meaningful
features from existing housing characteristics.
"""

import numpy as np
import pandas as pd


STRUCTURAL_MISSING = {
    "PoolQC": "NoPool",
    "MiscFeature": "NoMiscFeature",
    "Alley": "NoAlley",
    "Fence": "NoFence",
    "FireplaceQu": "NoFireplace",
    "GarageType": "NoGarage",
    "GarageFinish": "NoGarage",
    "GarageQual": "NoGarage",
    "GarageCond": "NoGarage",
    "BsmtQual": "NoBasement",
    "BsmtCond": "NoBasement",
    "BsmtExposure": "NoBasement",
    "BsmtFinType1": "NoBasement",
    "BsmtFinType2": "NoBasement"
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features and handle structural missingness."""

    df = df.copy()

    # Remove the identifier column.
    df = df.drop(columns=["Id"], errors="ignore")

    # Handle missing values that represent absent amenities.
    for column, value in STRUCTURAL_MISSING.items():
        if column in df.columns:
            df[column] = df[column].astype("string").fillna(value)

    # Handle masonry veneer information conservatively.
    no_veneer = df["MasVnrArea"].eq(0)
    df["MasVnrType"] = df["MasVnrType"].astype("string")

    df.loc[
        no_veneer & df["MasVnrType"].isna(),
        "MasVnrType"
    ] = "NoVeneer"

    df["MasVnrType"] = df["MasVnrType"].replace(
        "None", "NoVeneer"
    )

    # Treat numeric category codes as categorical variables.
    for column in ["MSSubClass", "MoSold"]:
        if column in df.columns:
            df[column] = df[column].astype("string")

    # Total floor area.
    df["TotalSF"] = (
        df["TotalBsmtSF"]
        + df["1stFlrSF"]
        + df["2ndFlrSF"]
    )

    # Age of the house at the time of sale.
    df["HouseAge"] = (
        df["YrSold"] - df["YearBuilt"]
    ).clip(lower=0)

    # Time elapsed since the last renovation.
    df["YearsSinceRemodel"] = (
        df["YrSold"] - df["YearRemodAdd"]
    ).clip(lower=0)

    # Total bathrooms, including half bathrooms.
    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )

    # Total porch area.
    df["TotalPorchSF"] = (
        df["OpenPorchSF"]
        + df["EnclosedPorch"]
        + df["3SsnPorch"]
        + df["ScreenPorch"]
    )

    # Binary indicators.
    df["HasGarage"] = (
        df["GarageCars"] > 0
    ).astype(int)

    df["HasBasement"] = (
        df["TotalBsmtSF"] > 0
    ).astype(int)

    df["HasFireplace"] = (
        df["Fireplaces"] > 0
    ).astype(int)

    # Normalize categorical types and missing value representation.
    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical_columns:
        values = df[column].astype("string").astype(object)

        df[column] = values.where(
            pd.notna(values), np.nan
        )

    return df

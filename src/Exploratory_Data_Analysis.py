"""
Exploratory Data Analysis for the Ames Housing dataset.

Analyzes training data, identifies missing values,
explores feature relationships, and generates
publication-quality visualizations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "SalePrice"

sns.set_theme(style="whitegrid", palette="deep")

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.size": 10
})


def load_data() -> pd.DataFrame:
    """Load the training dataset."""

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Run data_loader.py first."
        )

    return pd.read_csv(TRAIN_PATH)


def save_figure(filename: str) -> None:
    """Save the current figure and release memory."""

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved figure: {filename}")


def dataset_overview(df: pd.DataFrame) -> None:
    """Display general dataset information."""

    features = df.drop(
        columns=[TARGET, "Id"],
        errors="ignore"
    )

    numerical = features.select_dtypes(include="number")
    categorical = features.select_dtypes(exclude="number")

    print("\n" + "=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)

    print(f"Samples: {len(df)}")
    print(f"Features: {features.shape[1]}")
    print(f"Numerical features: {numerical.shape[1]}")
    print(f"Categorical features: {categorical.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\nTarget statistics:")
    print(df[TARGET].describe())

    df.describe(include="all").T.to_csv(
        REPORT_DIR / "dataset_summary.csv"
    )


def target_distribution(df: pd.DataFrame) -> None:
    """Analyze original and log-transformed sale prices."""

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        df[TARGET],
        bins=35,
        kde=True,
        color="#2563EB",
        ax=axes[0]
    )

    axes[0].set_title("Distribution of Sale Prices")
    axes[0].set_xlabel("Sale Price (USD)")
    axes[0].set_ylabel("Number of Houses")

    sns.histplot(
        np.log1p(df[TARGET]),
        bins=35,
        kde=True,
        color="#059669",
        ax=axes[1]
    )

    axes[1].set_title("Log-Transformed Sale Prices")
    axes[1].set_xlabel("Log Sale Price")
    axes[1].set_ylabel("Number of Houses")

    print(f"\nTarget skewness: {df[TARGET].skew():.3f}")

    save_figure("01_target_distribution.png")


def missing_value_analysis(df: pd.DataFrame) -> None:
    """Identify and visualize missing values."""

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100
    })

    missing = missing[missing["missing_count"] > 0]

    missing = missing.sort_values(
        "missing_percentage",
        ascending=False
    )

    missing.to_csv(REPORT_DIR / "missing_values.csv")

    print("\nFeatures with missing values:")
    print(missing.round(2).to_string())

    if missing.empty:
        return

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=missing.head(20),
        x="missing_percentage",
        y=missing.head(20).index,
        color="#2563EB"
    )

    plt.title("Top Features with Missing Values")
    plt.xlabel("Missing Values (%)")
    plt.ylabel("Feature")

    save_figure("02_missing_values.png")


def correlation_analysis(df: pd.DataFrame) -> None:
    """Analyze correlations between numerical variables."""

    numerical = df.select_dtypes(include="number")

    numerical = numerical.drop(
        columns=["Id"],
        errors="ignore"
    )

    correlation = numerical.corr()

    target_correlation = (
        correlation[TARGET]
        .drop(TARGET)
        .dropna()
    )

    top_features = (
        target_correlation.abs()
        .sort_values(ascending=False)
        .head(12)
        .index
        .tolist()
    )

    print("\nTop numerical correlations with SalePrice:")
    print(target_correlation.loc[top_features].round(3))

    target_correlation.sort_values(
        ascending=False
    ).to_csv(
        REPORT_DIR / "target_correlations.csv",
        header=["correlation"]
    )

    selected = [TARGET] + top_features

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        correlation.loc[selected, selected],
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap")

    save_figure("03_correlation_heatmap.png")


def feature_relationships(df: pd.DataFrame) -> None:
    """Explore important features and sale prices."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.scatterplot(
        data=df,
        x="GrLivArea",
        y=TARGET,
        alpha=0.6,
        color="#2563EB",
        ax=axes[0, 0]
    )

    axes[0, 0].set_title("Living Area vs. Sale Price")
    axes[0, 0].set_xlabel("Living Area (sq ft)")

    sns.boxplot(
        data=df,
        x="OverallQual",
        y=TARGET,
        color="#60A5FA",
        ax=axes[0, 1]
    )

    axes[0, 1].set_title("Overall Quality vs. Sale Price")
    axes[0, 1].set_xlabel("Overall Quality (1-10)")

    sns.scatterplot(
        data=df,
        x="YearBuilt",
        y=TARGET,
        alpha=0.6,
        color="#059669",
        ax=axes[1, 0]
    )

    axes[1, 0].set_title("Construction Year vs. Sale Price")
    axes[1, 0].set_xlabel("Year Built")

    sns.boxplot(
        data=df,
        x="GarageCars",
        y=TARGET,
        color="#F59E0B",
        ax=axes[1, 1]
    )

    axes[1, 1].set_title("Garage Capacity vs. Sale Price")
    axes[1, 1].set_xlabel("Garage Capacity (Cars)")

    for ax in axes.flat:
        ax.set_ylabel("Sale Price (USD)")

    save_figure("04_feature_relationships.png")


def neighborhood_analysis(df: pd.DataFrame) -> None:
    """Compare median sale prices across neighborhoods."""

    neighborhood_stats = (
        df.groupby("Neighborhood", observed=True)[TARGET]
        .agg(["count", "mean", "median"])
        .sort_values("median", ascending=False)
    )

    neighborhood_stats.to_csv(
        REPORT_DIR / "neighborhood_statistics.csv"
    )

    # Avoid ranking neighborhoods with very few samples.
    reliable_groups = neighborhood_stats[
        neighborhood_stats["count"] >= 5
    ]

    top_neighborhoods = reliable_groups.head(15)

    plt.figure(figsize=(11, 7))

    sns.barplot(
        x=top_neighborhoods["median"],
        y=top_neighborhoods.index,
        color="#059669"
    )

    plt.title("Top Neighborhoods by Median Sale Price")
    plt.xlabel("Median Sale Price (USD)")
    plt.ylabel("Neighborhood")

    save_figure("05_neighborhood_analysis.png")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    dataset_overview(df)
    target_distribution(df)
    missing_value_analysis(df)
    correlation_analysis(df)
    feature_relationships(df)
    neighborhood_analysis(df)

    print("\n" + "=" * 50)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 50)
    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

"""
Final evaluation on the untouched holdout test dataset.

Generates regression metrics, residual diagnostics,
price segment analysis, and publication-ready figures.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "SalePrice"

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "font.size": 10
})


def calculate_metrics(y_true, y_pred):
    """Calculate regression performance metrics."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    absolute_errors = np.abs(y_true - y_pred)

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "MSE": float(
            mean_squared_error(y_true, y_pred)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "R2": float(
            r2_score(y_true, y_pred)
        ),
        "Median_Absolute_Error": float(
            median_absolute_error(y_true, y_pred)
        ),
        "MAPE_Percent": float(
            np.mean(absolute_errors / y_true) * 100
        ),
        "Mean_Residual": float(
            np.mean(y_true - y_pred)
        ),
        "Within_10_Percent": float(
            np.mean(
                absolute_errors / y_true <= 0.10
            ) * 100
        ),
        "Within_20_Percent": float(
            np.mean(
                absolute_errors / y_true <= 0.20
            ) * 100
        )
    }


def save_figure(filename):
    """Save the current figure."""

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved figure: {filename}")


def plot_prediction_diagnostics(results, model_name):
    """Visualize prediction accuracy and residual behavior."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 12)
    )

    actual = results["Actual_Price"]
    predicted = results["Predicted_Price"]
    residuals = results["Residual"]
    absolute_errors = results["Absolute_Error"]

    currency_formatter = mtick.StrMethodFormatter(
        "${x:,.0f}"
    )

    # Actual vs predicted prices.
    axes[0, 0].scatter(
        actual,
        predicted,
        alpha=0.65,
        color="#2563EB",
        edgecolors="white",
        linewidth=0.4
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    axes[0, 0].plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="#DC2626",
        linewidth=2,
        label="Perfect Prediction"
    )

    axes[0, 0].set_title("Actual vs. Predicted Prices")
    axes[0, 0].set_xlabel("Actual Sale Price")
    axes[0, 0].set_ylabel("Predicted Sale Price")
    axes[0, 0].legend()

    axes[0, 0].xaxis.set_major_formatter(currency_formatter)
    axes[0, 0].yaxis.set_major_formatter(currency_formatter)

    # Residuals vs predicted prices.
    axes[0, 1].scatter(
        predicted,
        residuals,
        alpha=0.65,
        color="#059669",
        edgecolors="white",
        linewidth=0.4
    )

    axes[0, 1].axhline(
        0,
        color="#DC2626",
        linestyle="--",
        linewidth=2
    )

    axes[0, 1].set_title("Residuals vs. Predicted Prices")
    axes[0, 1].set_xlabel("Predicted Sale Price")
    axes[0, 1].set_ylabel("Residual (Actual - Predicted)")

    axes[0, 1].xaxis.set_major_formatter(currency_formatter)
    axes[0, 1].yaxis.set_major_formatter(currency_formatter)

    # Residual distribution.
    sns.histplot(
        residuals,
        bins=30,
        kde=True,
        color="#7C3AED",
        ax=axes[1, 0]
    )

    axes[1, 0].axvline(
        0,
        color="#DC2626",
        linestyle="--"
    )

    axes[1, 0].set_title("Residual Distribution")
    axes[1, 0].set_xlabel("Residual (USD)")
    axes[1, 0].set_ylabel("Number of Houses")

    axes[1, 0].xaxis.set_major_formatter(currency_formatter)

    # Absolute prediction error distribution.
    sns.histplot(
        absolute_errors,
        bins=30,
        color="#F59E0B",
        ax=axes[1, 1]
    )

    axes[1, 1].axvline(
        absolute_errors.mean(),
        color="#DC2626",
        linestyle="--",
        linewidth=2,
        label="Mean Absolute Error"
    )

    axes[1, 1].set_title("Absolute Error Distribution")
    axes[1, 1].set_xlabel("Absolute Prediction Error")
    axes[1, 1].set_ylabel("Number of Houses")
    axes[1, 1].legend()

    axes[1, 1].xaxis.set_major_formatter(currency_formatter)

    fig.suptitle(
        f"{model_name} | Holdout Test Diagnostics",
        fontsize=19,
        fontweight="bold"
    )

    save_figure("10_prediction_diagnostics.png")


def analyze_price_segments(results):
    """Evaluate model performance across price ranges."""

    results = results.copy()

    results["Price_Segment"] = pd.cut(
        results["Actual_Price"],
        bins=[
            0,
            100000,
            150000,
            200000,
            300000,
            500000,
            np.inf
        ],
        labels=[
            "Below $100K",
            "$100K-$150K",
            "$150K-$200K",
            "$200K-$300K",
            "$300K-$500K",
            "Above $500K"
        ]
    )

    segment_rows = []

    for segment, group in results.groupby(
        "Price_Segment",
        observed=True
    ):

        metrics = calculate_metrics(
            group["Actual_Price"],
            group["Predicted_Price"]
        )

        segment_rows.append({
            "Price_Segment": str(segment),
            "Samples": len(group),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "MAPE_Percent": metrics["MAPE_Percent"]
        })

    segments = pd.DataFrame(segment_rows)

    segments.to_csv(
        REPORT_DIR / "price_segment_analysis.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
    )

    sns.barplot(
        data=segments,
        x="MAE",
        y="Price_Segment",
        color="#2563EB",
        ax=axes[0]
    )

    axes[0].set_title("Absolute Error by Price Segment")
    axes[0].set_xlabel("MAE (USD)")
    axes[0].set_ylabel("")

    axes[0].xaxis.set_major_formatter(
        mtick.StrMethodFormatter("${x:,.0f}")
    )

    sns.barplot(
        data=segments,
        x="MAPE_Percent",
        y="Price_Segment",
        color="#059669",
        ax=axes[1]
    )

    axes[1].set_title("Relative Error by Price Segment")
    axes[1].set_xlabel("MAPE (%)")
    axes[1].set_ylabel("")

    for container in axes[1].containers:
        axes[1].bar_label(
            container,
            fmt="%.1f%%",
            padding=4
        )

    axes[1].margins(x=0.15)

    fig.suptitle(
        "Model Performance Across Housing Price Ranges",
        fontsize=17,
        fontweight="bold"
    )

    save_figure("11_price_segment_performance.png")

    return segments


def plot_baseline_comparison(baseline, final, model_name):
    """Compare the final model against the baseline."""

    metrics = ["MAE", "RMSE", "Median_Absolute_Error"]

    comparison = pd.DataFrame({
        "Metric": metrics * 2,
        "Value": (
            [baseline[m] for m in metrics]
            + [final[m] for m in metrics]
        ),
        "Model": (
            ["Baseline"] * len(metrics)
            + [model_name] * len(metrics)
        )
    })

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        data=comparison,
        x="Metric",
        y="Value",
        hue="Model",
        palette=["#94A3B8", "#059669"]
    )

    ax.yaxis.set_major_formatter(
        mtick.StrMethodFormatter("${x:,.0f}")
    )

    plt.title(
        "Baseline vs. Final Model — Holdout Test Set",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("")
    plt.ylabel("Prediction Error (USD)")

    save_figure("12_baseline_comparison.png")


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python -m src.tune"
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    model_name = metadata["Model"]

    # Load only the locally trained, trusted model.
    model = joblib.load(MODEL_PATH)

    X_test = test_df.drop(columns=[TARGET])
    X_test = X_test[metadata["Input_Features"]]

    y_test = test_df[TARGET].to_numpy()

    print("=" * 60)
    print("FINAL HOLDOUT TEST EVALUATION")
    print("=" * 60)

    print(f"Selected model: {model_name}")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")

    # Generate final predictions.
    predictions = model.predict(X_test)

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions detected.")

    # Baseline uses the mean of training prices only.
    baseline_predictions = np.full(
        len(y_test),
        train_df[TARGET].mean()
    )

    final_metrics = calculate_metrics(
        y_test,
        predictions
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    improvement = (
        1
        - final_metrics["RMSE"]
        / baseline_metrics["RMSE"]
    ) * 100

    results = pd.DataFrame({
        "Actual_Price": y_test,
        "Predicted_Price": predictions,
        "Residual": y_test - predictions,
        "Absolute_Error": np.abs(y_test - predictions),
        "Percentage_Error": (
            np.abs(y_test - predictions)
            / y_test * 100
        )
    })

    if "Id" in test_df.columns:
        results.insert(
            0,
            "Id",
            test_df["Id"].to_numpy()
        )

    results.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    # Record the effective model parameters, including
    # the original configuration if tuning selected it.
    effective_params = (
        model.regressor_
        .named_steps["model"]
        .get_params()
    )

    evaluation_report = {
        "Model": model_name,
        "Target_Transform": metadata["Target_Transform"],
        "Training_Samples": len(train_df),
        "Test_Samples": len(test_df),
        "Cross_Validation_RMSE": metadata["CV_RMSE"],
        "Cross_Validation_R2": metadata["CV_R2"],
        "Test_Metrics": final_metrics,
        "Baseline_Test_Metrics": baseline_metrics,
        "RMSE_Improvement_Percent": improvement,
        "Effective_Model_Parameters": effective_params
    }

    with open(
        REPORT_DIR / "final_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            evaluation_report,
            file,
            indent=4,
            default=str
        )

    plot_prediction_diagnostics(
        results,
        model_name
    )

    segments = analyze_price_segments(results)

    plot_baseline_comparison(
        baseline_metrics,
        final_metrics,
        model_name
    )

    print("\n" + "=" * 60)
    print("FINAL TEST METRICS")
    print("=" * 60)

    print(f"MAE:  ${final_metrics['MAE']:,.2f}")
    print(f"RMSE: ${final_metrics['RMSE']:,.2f}")
    print(f"R2:   {final_metrics['R2']:.4f}")

    print(
        f"Median Absolute Error: "
        f"${final_metrics['Median_Absolute_Error']:,.2f}"
    )

    print(
        f"MAPE: "
        f"{final_metrics['MAPE_Percent']:.2f}%"
    )

    print(
        f"Predictions within 10% of actual price: "
        f"{final_metrics['Within_10_Percent']:.2f}%"
    )

    print(
        f"Predictions within 20% of actual price: "
        f"{final_metrics['Within_20_Percent']:.2f}%"
    )

    print(
        f"Mean residual: "
        f"${final_metrics['Mean_Residual']:,.2f}"
    )

    print("\nBASELINE COMPARISON")

    print(
        f"Baseline RMSE: "
        f"${baseline_metrics['RMSE']:,.2f}"
    )

    print(
        f"Final model RMSE: "
        f"${final_metrics['RMSE']:,.2f}"
    )

    print(f"RMSE improvement: {improvement:.2f}%")

    print("\nCROSS-VALIDATION VS. TEST")

    print(
        f"CV RMSE: "
        f"${metadata['CV_RMSE']:,.2f}"
    )

    print(
        f"Test RMSE: "
        f"${final_metrics['RMSE']:,.2f}"
    )

    print("\nPRICE SEGMENT PERFORMANCE")
    print(segments.round(2).to_string(index=False))

    print("\n" + "=" * 60)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

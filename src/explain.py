"""
Explainable AI for the final XGBoost regression model.

Computes exact TreeSHAP feature contributions, global
feature importance, and individual prediction explanations.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import shap
import xgboost as xgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "SalePrice"
RANDOM_STATE = 42
SAMPLE_SIZE = 300
TOP_FEATURES = 20

sns.set_theme(style="whitegrid")


def load_model():
    """Load the locally trained model and its metadata."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.tune first."
        )

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    if metadata["Model"] != "XGBoost":
        raise ValueError(
            "This explanation module requires XGBoost."
        )

    if metadata["Target_Transform"] != "Raw":
        raise ValueError(
            "USD explanations require an untransformed target."
        )

    return model, metadata


def explain_predictions(model, X):
    """Return exact SHAP contributions for raw input data."""

    pipeline = model.regressor_

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    X_processed = preprocessor.transform(X)

    feature_names = (
        preprocessor
        .named_steps["column_transformer"]
        .get_feature_names_out()
    )

    feature_names = [
        name.split("__", 1)[-1]
        for name in feature_names
    ]

    booster = estimator.get_booster()

    matrix = xgb.DMatrix(X_processed)

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
        approx_contribs=False
    )

    shap_values = contributions[:, :-1]
    base_values = contributions[:, -1]

    predictions = model.predict(X)

    reconstructed = (
        base_values.astype(np.float64)
        + shap_values.astype(np.float64).sum(axis=1)
    )

    max_error = float(
        np.max(np.abs(reconstructed - predictions))
    )

    if not np.allclose(
        reconstructed,
        predictions,
        rtol=1e-5,
        atol=0.1
    ):
        raise ValueError(
            "SHAP additivity verification failed."
        )

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=np.asarray(X_processed),
        feature_names=feature_names
    )

    return explanation, predictions, max_error


def save_figure(filename):
    """Save the active matplotlib figure."""

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close("all")

    print(f"Saved figure: {filename}")


def global_feature_importance(explanation):
    """Rank features by mean absolute SHAP contribution."""

    importance = pd.DataFrame({
        "Feature": explanation.feature_names,
        "Mean_Absolute_SHAP": np.abs(
            explanation.values
        ).mean(axis=0),
        "Mean_SHAP": explanation.values.mean(axis=0)
    })

    importance = (
        importance
        .sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    importance.to_csv(
        REPORT_DIR / "shap_feature_importance.csv",
        index=False
    )

    top = importance.head(TOP_FEATURES)

    plt.figure(figsize=(12, 9))

    ax = sns.barplot(
        data=top,
        x="Mean_Absolute_SHAP",
        y="Feature",
        color="#2563EB"
    )

    ax.xaxis.set_major_formatter(
        mtick.StrMethodFormatter("${x:,.0f}")
    )

    plt.title(
        "Global Feature Importance — SHAP",
        fontsize=17,
        fontweight="bold"
    )

    plt.xlabel("Mean Absolute SHAP Contribution (USD)")
    plt.ylabel("")

    plt.tight_layout()

    save_figure(
        "13_shap_feature_importance.png"
    )

    return importance


def plot_beeswarm(explanation):
    """Visualize the direction and magnitude of contributions."""

    plt.close("all")

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        "SHAP Summary — Feature Impact",
        fontsize=15,
        pad=15
    )

    plt.xlabel("SHAP Value (Impact on Price in USD)")

    save_figure("14_shap_beeswarm.png")


def local_explanation(
    explanation,
    predictions,
    X,
    y
):
    """Explain a representative individual prediction."""

    # Select a house near the median predicted price.
    median_prediction = np.median(predictions)

    index = int(
        np.argmin(
            np.abs(predictions - median_prediction)
        )
    )

    individual = explanation[index]

    plt.close("all")

    shap.plots.waterfall(
        individual,
        max_display=12,
        show=False
    )

    save_figure("15_shap_waterfall.png")

    contributions = pd.DataFrame({
        "Feature": explanation.feature_names,
        "Feature_Value": individual.data,
        "SHAP_Contribution": individual.values
    })

    contributions["Absolute_Contribution"] = (
        contributions["SHAP_Contribution"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute_Contribution",
        ascending=False
    )

    contributions.to_csv(
        REPORT_DIR / "individual_shap_contributions.csv",
        index=False
    )

    summary = {
        "House_Id": (
            int(X.iloc[index]["Id"])
            if "Id" in X.columns
            else None
        ),
        "Actual_Price": float(y.iloc[index]),
        "Predicted_Price": float(predictions[index]),
        "Base_Value": float(individual.base_values),
        "Total_SHAP_Contribution": float(
            individual.values.astype(np.float64).sum()
        ),
        "Absolute_Error": float(
            abs(y.iloc[index] - predictions[index])
        )
    }

    with open(
        REPORT_DIR / "individual_explanation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("INDIVIDUAL PREDICTION EXPLANATION")
    print("=" * 60)

    print(f"House ID: {summary['House_Id']}")

    print(
        f"Base prediction: "
        f"${summary['Base_Value']:,.2f}"
    )

    print(
        f"Total feature contribution: "
        f"${summary['Total_SHAP_Contribution']:,.2f}"
    )

    print(
        f"Predicted price: "
        f"${summary['Predicted_Price']:,.2f}"
    )

    print(
        f"Actual price: "
        f"${summary['Actual_Price']:,.2f}"
    )

    print("\nTop individual feature contributions:")

    print(
        contributions[
            ["Feature", "SHAP_Contribution"]
        ]
        .head(10)
        .round(2)
        .to_string(index=False)
    )

    return summary


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, metadata = load_model()

    df = pd.read_csv(TRAIN_PATH)

    # Explain training examples without changing the final model.
    sample = (
        df.sample(
            n=min(SAMPLE_SIZE, len(df)),
            random_state=RANDOM_STATE
        )
        .reset_index(drop=True)
    )

    X = sample[metadata["Input_Features"]]
    y = sample[TARGET]

    print("=" * 60)
    print("EXPLAINABLE AI — TREESHAP ANALYSIS")
    print("=" * 60)

    print(f"Selected model: {metadata['Model']}")
    print(f"Explained houses: {len(X)}")

    print("\nComputing SHAP values...")

    explanation, predictions, max_error = (
        explain_predictions(model, X)
    )

    print(f"SHAP matrix shape: {explanation.values.shape}")

    print(
        f"Maximum reconstruction error: "
        f"${max_error:.6f}"
    )

    print("SHAP additivity verification passed.")

    importance = global_feature_importance(
        explanation
    )

    plot_beeswarm(explanation)

    print("\n" + "=" * 60)
    print("TOP 15 MOST INFLUENTIAL FEATURES")
    print("=" * 60)

    print(
        importance[
            ["Feature", "Mean_Absolute_SHAP"]
        ]
        .head(15)
        .round(2)
        .to_string(index=False)
    )

    local_explanation(
        explanation,
        predictions,
        X,
        y
    )

    print("\n" + "=" * 60)
    print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

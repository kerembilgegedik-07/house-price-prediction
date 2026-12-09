"""
Train and benchmark multiple regression models using
leakage-safe preprocessing and cross-validation.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate

from xgboost import XGBRegressor

from src.preprocessing import build_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "SalePrice"
RANDOM_STATE = 42
N_SPLITS = 5

sns.set_theme(style="whitegrid")


def build_model_pipeline(
    model,
    scale_numeric=True,
    polynomial=False
):
    """Combine preprocessing and regression into one pipeline."""

    preprocessor = build_preprocessor(
        scale_numeric=scale_numeric
    )

    if polynomial:
        column_transformer = preprocessor.named_steps[
            "column_transformer"
        ]

        numerical_pipeline = column_transformer.transformers[0][1]

        numerical_pipeline.steps.append(
            (
                "polynomial",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False
                )
            )
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def get_models():
    """Define candidate regression pipelines."""

    return {
        "Baseline": build_model_pipeline(
            DummyRegressor(strategy="mean"),
            scale_numeric=False
        ),

        "Linear Regression": build_model_pipeline(
            LinearRegression()
        ),

        "Ridge": build_model_pipeline(
            Ridge(alpha=10.0)
        ),

        "Lasso": build_model_pipeline(
            Lasso(
                alpha=100.0,
                max_iter=30000
            )
        ),

        "Polynomial Ridge": build_model_pipeline(
            Ridge(alpha=100.0),
            polynomial=True
        ),

        "Decision Tree": build_model_pipeline(
            DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=5,
                random_state=RANDOM_STATE
            ),
            scale_numeric=False
        ),

        "Random Forest": build_model_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_leaf=2,
                max_features=0.7,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            scale_numeric=False
        ),

        "Gradient Boosting": build_model_pipeline(
            GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE
            ),
            scale_numeric=False
        ),

        "XGBoost": build_model_pipeline(
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=400,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=4,
                verbosity=0
            ),
            scale_numeric=False
        )
    }


def benchmark_models(X, y):
    """Evaluate all models using identical cross-validation folds."""

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    results = []
    models = get_models()

    for index, (name, model) in enumerate(models.items(), start=1):

        print("\n" + "=" * 55)
        print(f"[{index}/{len(models)}] Training {name}")
        print("=" * 55)

        scores = cross_validate(
            estimator=model,
            X=X,
            y=y,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
            error_score="raise"
        )

        result = {
            "Model": name,
            "CV_MAE": -scores["test_mae"].mean(),
            "CV_RMSE": -scores["test_rmse"].mean(),
            "CV_RMSE_STD": scores["test_rmse"].std(),
            "CV_R2": scores["test_r2"].mean(),
            "Train_RMSE": -scores["train_rmse"].mean(),
            "Fit_Time_Seconds": scores["fit_time"].mean()
        }

        result["Generalization_Gap"] = (
            result["CV_RMSE"] - result["Train_RMSE"]
        )

        results.append(result)

        print(f"CV MAE:  ${result['CV_MAE']:,.2f}")
        print(f"CV RMSE: ${result['CV_RMSE']:,.2f}")
        print(f"CV R2:   {result['CV_R2']:.4f}")
        print(f"Fit time: {result['Fit_Time_Seconds']:.2f}s")

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        "CV_RMSE",
        ascending=True
    ).reset_index(drop=True)

    leaderboard.index += 1
    leaderboard.index.name = "Rank"

    return leaderboard


def generate_comparison_plots(results):
    """Generate model performance visualizations."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 7)
    )

    colors = [
        "#059669" if i == 0 else "#64748B"
        for i in range(len(results))
    ]

    axes[0].barh(
        results["Model"],
        results["CV_RMSE"],
        xerr=results["CV_RMSE_STD"],
        color=colors,
        capsize=4
    )

    axes[0].invert_yaxis()
    axes[0].set_title("Model Comparison — Cross-Validation RMSE")
    axes[0].set_xlabel("RMSE (USD) — Lower is Better")

    axes[1].barh(
        results["Model"],
        results["CV_R2"],
        color=colors
    )

    axes[1].invert_yaxis()
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Model Comparison — R² Score")
    axes[1].set_xlabel("R² — Higher is Better")

    fig.suptitle(
        "Ames Housing | Regression Model Benchmark",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "06_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Compare training and validation errors.
    comparison = results.melt(
        id_vars="Model",
        value_vars=["Train_RMSE", "CV_RMSE"],
        var_name="Dataset",
        value_name="RMSE"
    )

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=comparison,
        x="RMSE",
        y="Model",
        hue="Dataset",
        palette=["#2563EB", "#F59E0B"]
    )

    plt.title(
        "Training vs. Validation Error",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("RMSE (USD)")
    plt.ylabel("Model")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "07_generalization_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nModel comparison figures saved.")


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    print("=" * 55)
    print("HOUSE PRICE PREDICTION")
    print("REGRESSION MODEL BENCHMARK")
    print("=" * 55)

    print(f"Training samples: {len(X)}")
    print(f"Input features: {X.shape[1]}")
    print(f"Cross-validation folds: {N_SPLITS}")

    results = benchmark_models(X, y)

    results.to_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    generate_comparison_plots(results)

    print("\n" + "=" * 55)
    print("FINAL MODEL LEADERBOARD")
    print("=" * 55)

    print(results.round(4).to_string())

    best = results.iloc[0]

    baseline_rmse = results.loc[
        results["Model"] == "Baseline",
        "CV_RMSE"
    ].iloc[0]

    improvement = (
        1 - best["CV_RMSE"] / baseline_rmse
    ) * 100

    print("\nBEST MODEL")
    print(f"Model: {best['Model']}")
    print(f"CV MAE: ${best['CV_MAE']:,.2f}")
    print(f"CV RMSE: ${best['CV_RMSE']:,.2f}")
    print(f"CV R2: {best['CV_R2']:.4f}")

    print(
        f"RMSE improvement over baseline: "
        f"{improvement:.2f}%"
    )

    print("\nBenchmark completed successfully.")
    print(f"Results saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

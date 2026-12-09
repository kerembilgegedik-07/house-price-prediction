"""
Hyperparameter optimization for the best regression models.

Compares raw and log-transformed targets using identical
cross-validation folds and saves the best fitted pipeline.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    GridSearchCV,
    ParameterSampler,
    KFold
)

from src.train import get_models


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "SalePrice"
RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 12

sns.set_theme(style="whitegrid")


PARAMETER_SPACES = {
    "XGBoost": {
        "n_estimators": [200, 400, 600, 800],
        "learning_rate": [0.01, 0.03, 0.05, 0.08],
        "max_depth": [2, 3, 4, 5],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_alpha": [0, 0.1, 1, 10],
        "reg_lambda": [1, 5, 10, 20],
        "gamma": [0, 0.1, 1]
    },

    "Gradient Boosting": {
        "n_estimators": [200, 400, 600],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4],
        "min_samples_leaf": [2, 5, 10, 15],
        "min_samples_split": [2, 5, 10],
        "subsample": [0.7, 0.85, 1.0],
        "max_features": [0.6, 0.8, 1.0]
    }
}


def build_candidate_grid(model_name):
    """Generate reproducible hyperparameter configurations."""

    sampled_parameters = list(
        ParameterSampler(
            PARAMETER_SPACES[model_name],
            n_iter=N_ITER,
            random_state=RANDOM_STATE
        )
    )

    # Include the original benchmark configuration.
    configurations = [{}] + sampled_parameters

    candidate_grid = []

    for params in configurations:

        base_grid = {
            f"regressor__model__{key}": [value]
            for key, value in params.items()
        }

        # Raw target.
        candidate_grid.append({
            **base_grid,
            "func": [None],
            "inverse_func": [None]
        })

        # Log-transformed target.
        candidate_grid.append({
            **base_grid,
            "func": [np.log1p],
            "inverse_func": [np.expm1]
        })

    return candidate_grid


def get_target_transform(params):
    """Return the target transformation name."""

    return (
        "Log"
        if params.get("func") is np.log1p
        else "Raw"
    )


def serialize_params(params):
    """Convert hyperparameters into readable JSON."""

    return {
        key.replace("regressor__model__", ""): (
            value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in params.items()
        if key not in ["func", "inverse_func"]
    }


def tune_model(name, pipeline, X, y, cv):
    """Optimize a single regression model."""

    estimator = TransformedTargetRegressor(
        regressor=pipeline
    )

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2"
    }

    candidate_grid = build_candidate_grid(name)

    print("\n" + "=" * 60)
    print(f"OPTIMIZING {name.upper()}")
    print("=" * 60)

    print(
        f"Candidate configurations: {len(candidate_grid)}"
    )

    search = GridSearchCV(
        estimator=estimator,
        param_grid=candidate_grid,
        scoring=scoring,
        refit="rmse",
        cv=cv,
        n_jobs=1,
        verbose=1,
        return_train_score=True,
        error_score="raise"
    )

    search.fit(X, y)

    best_index = search.best_index_
    cv_results = search.cv_results_

    summary = {
        "Model": name,

        "Target_Transform": get_target_transform(
            search.best_params_
        ),

        "CV_RMSE": float(
            -cv_results["mean_test_rmse"][best_index]
        ),

        "CV_RMSE_STD": float(
            cv_results["std_test_rmse"][best_index]
        ),

        "CV_MAE": float(
            -cv_results["mean_test_mae"][best_index]
        ),

        "CV_R2": float(
            cv_results["mean_test_r2"][best_index]
        ),

        "Train_RMSE": float(
            -cv_results["mean_train_rmse"][best_index]
        ),

        "Best_Parameters": serialize_params(
            search.best_params_
        )
    }

    summary["Generalization_Gap"] = (
        summary["CV_RMSE"]
        - summary["Train_RMSE"]
    )

    experiments = []

    for index, params in enumerate(cv_results["params"]):

        experiments.append({
            "Model": name,

            "Target_Transform": get_target_transform(
                params
            ),

            "CV_RMSE": -cv_results[
                "mean_test_rmse"
            ][index],

            "CV_RMSE_STD": cv_results[
                "std_test_rmse"
            ][index],

            "CV_MAE": -cv_results[
                "mean_test_mae"
            ][index],

            "CV_R2": cv_results[
                "mean_test_r2"
            ][index],

            "Train_RMSE": -cv_results[
                "mean_train_rmse"
            ][index],

            "Fit_Time_Seconds": cv_results[
                "mean_fit_time"
            ][index],

            "Parameters": json.dumps(
                serialize_params(params)
            )
        })

    print("\nBest configuration:")
    print(json.dumps(
        summary["Best_Parameters"],
        indent=2
    ))

    print(
        f"Target transformation: "
        f"{summary['Target_Transform']}"
    )

    print(f"CV RMSE: ${summary['CV_RMSE']:,.2f}")
    print(f"CV MAE:  ${summary['CV_MAE']:,.2f}")
    print(f"CV R2:   {summary['CV_R2']:.4f}")

    return (
        summary,
        search.best_estimator_,
        pd.DataFrame(experiments)
    )


def generate_tuning_plots(experiments, leaderboard):
    """Visualize hyperparameter optimization results."""

    comparison = (
        experiments
        .groupby(
            ["Model", "Target_Transform"],
            as_index=False
        )["CV_RMSE"]
        .min()
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=comparison,
        x="Model",
        y="CV_RMSE",
        hue="Target_Transform",
        palette=["#2563EB", "#059669"]
    )

    plt.title(
        "Raw vs. Log-Transformed Target",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("")
    plt.ylabel("Best CV RMSE (USD)")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "08_target_transformation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Compare original and optimized model performance.
    original = pd.read_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    original = original[
        original["Model"].isin(
            leaderboard["Model"]
        )
    ][["Model", "CV_RMSE"]].copy()

    original["Configuration"] = "Original"

    optimized = leaderboard[
        ["Model", "CV_RMSE"]
    ].copy()

    optimized["Configuration"] = "Optimized"

    comparison = pd.concat(
        [original, optimized],
        ignore_index=True
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=comparison,
        x="Model",
        y="CV_RMSE",
        hue="Configuration",
        palette=["#64748B", "#059669"]
    )

    plt.title(
        "Performance Before and After Optimization",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("")
    plt.ylabel("Cross-Validation RMSE (USD)")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "09_hyperparameter_optimization.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nOptimization figures saved.")


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    models = get_models()

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    summaries = []
    all_experiments = []
    fitted_models = {}

    for model_name in PARAMETER_SPACES:

        summary, fitted_model, experiments = tune_model(
            name=model_name,
            pipeline=models[model_name],
            X=X,
            y=y,
            cv=cv
        )

        summaries.append(summary)
        all_experiments.append(experiments)

        fitted_models[model_name] = fitted_model

    leaderboard = (
        pd.DataFrame(summaries)
        .sort_values("CV_RMSE")
        .reset_index(drop=True)
    )

    experiments = (
        pd.concat(
            all_experiments,
            ignore_index=True
        )
        .sort_values("CV_RMSE")
        .reset_index(drop=True)
    )

    experiments.to_csv(
        REPORT_DIR / "tuning_experiments.csv",
        index=False
    )

    leaderboard.to_csv(
        REPORT_DIR / "tuning_leaderboard.csv",
        index=False
    )

    generate_tuning_plots(
        experiments,
        leaderboard
    )

    best_name = leaderboard.iloc[0]["Model"]

    best_summary = next(
        item for item in summaries
        if item["Model"] == best_name
    )

    best_model = fitted_models[best_name]

    # GridSearchCV refits the selected configuration
    # using the complete training dataset.
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib",
        compress=3
    )

    metadata = {
        **best_summary,
        "Training_Samples": len(X),
        "Input_Features": X.columns.tolist(),
        "Cross_Validation_Folds": N_SPLITS,
        "Random_State": RANDOM_STATE,
        "Evaluated_Configurations": len(experiments),
        "Test_Set_Used": False
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("OPTIMIZED MODEL LEADERBOARD")
    print("=" * 60)

    columns = [
        "Model",
        "Target_Transform",
        "CV_RMSE",
        "CV_MAE",
        "CV_R2",
        "Train_RMSE",
        "Generalization_Gap"
    ]

    print(
        leaderboard[columns]
        .round(4)
        .to_string(index=False)
    )

    original_results = pd.read_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    original_rmse = original_results[
        original_results["Model"] == best_name
    ]["CV_RMSE"].iloc[0]

    improvement = (
        1 - best_summary["CV_RMSE"] / original_rmse
    ) * 100

    print("\n" + "=" * 60)
    print("FINAL SELECTED MODEL")
    print("=" * 60)

    print(f"Model: {best_name}")

    print(
        f"Target: {best_summary['Target_Transform']}"
    )

    print(f"Original RMSE: ${original_rmse:,.2f}")

    print(
        f"Optimized RMSE: "
        f"${best_summary['CV_RMSE']:,.2f}"
    )

    print(f"Optimization improvement: {improvement:.2f}%")

    print(
        f"Configurations evaluated: {len(experiments)}"
    )

    print(
        f"Cross-validation fits: "
        f"{len(experiments) * N_SPLITS}"
    )

    print(
        f"\nModel saved to: "
        f"{MODEL_DIR / 'best_model.joblib'}"
    )

    print("Final test set remains untouched.")
    print("Hyperparameter optimization completed.")


if __name__ == "__main__":
    main()

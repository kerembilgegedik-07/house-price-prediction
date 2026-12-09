"""
Interactive house price prediction dashboard.

Provides individual predictions, local SHAP explanations,
model evaluation reports, and batch inference.
"""

import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.explain import explain_predictions


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"

TARGET = "SalePrice"

st.set_page_config(
    page_title="Real Estate Intelligence",
    page_icon="🏠",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "best_model.joblib"
    )


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def show_figure(filename):
    path = FIGURE_DIR / filename

    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Figure not found: {filename}")


def format_currency(value):
    return f"${value:,.0f}"


def show_local_explanation(model, property_data):
    explanation, predictions, _ = explain_predictions(
        model,
        property_data
    )

    individual = explanation[0]

    contributions = pd.DataFrame({
        "Feature": explanation.feature_names,
        "Contribution": individual.values
    })

    contributions["Magnitude"] = (
        contributions["Contribution"].abs()
    )

    top = (
        contributions
        .nlargest(12, "Magnitude")
        .sort_values("Contribution")
    )

    colors = [
        "#059669" if value >= 0 else "#DC2626"
        for value in top["Contribution"]
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top["Feature"],
        top["Contribution"],
        color=colors
    )

    ax.axvline(0, color="#64748B", linewidth=1)
    ax.set_xlabel("Contribution to predicted price (USD)")
    ax.set_title("Top Individual Feature Contributions")

    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Base Prediction",
        format_currency(individual.base_values)
    )

    c2.metric(
        "Total Feature Impact",
        f"${individual.values.sum():+,.0f}"
    )

    c3.metric(
        "Final Prediction",
        format_currency(predictions[0])
    )

    st.caption(
        "SHAP contributions explain the model's prediction. "
        "They do not establish causal effects on property prices."
    )


def price_estimator(model, metadata, train_df):

    st.header("Property Price Estimator")

    st.write(
        "Select a reference property and customize its "
        "characteristics to generate a model-based valuation."
    )

    features = metadata["Input_Features"]

    reference_options = train_df.index.tolist()

    def reference_label(index):
        row = train_df.loc[index]

        return (
            f"Property #{row['Id']} | "
            f"{row['Neighborhood']} | "
            f"{row['GrLivArea']:,.0f} sq ft"
        )

    reference_index = st.selectbox(
        "Reference property",
        options=reference_options,
        format_func=reference_label
    )

    reference = train_df.loc[[reference_index], features].copy()

    row = reference.iloc[0]
    widget_key = str(reference_index)

    st.caption(
        "Unedited features retain the values of the selected "
        "reference property. Its actual sale price is not used "
        "as an input."
    )

    with st.form(f"property_form_{widget_key}"):

        st.subheader("Property Characteristics")

        c1, c2, c3 = st.columns(3)

        with c1:

            overall_quality = st.slider(
                "Overall Quality",
                min_value=1,
                max_value=10,
                value=int(row["OverallQual"]),
                key=f"quality_{widget_key}"
            )

            overall_condition = st.slider(
                "Overall Condition",
                min_value=1,
                max_value=10,
                value=int(row["OverallCond"]),
                key=f"condition_{widget_key}"
            )

            lot_area = st.number_input(
                "Lot Area (sq ft)",
                min_value=1,
                value=int(row["LotArea"]),
                step=100,
                key=f"lot_{widget_key}"
            )

        with c2:

            first_floor = st.number_input(
                "First Floor Area (sq ft)",
                min_value=1,
                value=int(row["1stFlrSF"]),
                step=50,
                key=f"first_{widget_key}"
            )

            second_floor = st.number_input(
                "Second Floor Area (sq ft)",
                min_value=0,
                value=int(row["2ndFlrSF"]),
                step=50,
                key=f"second_{widget_key}"
            )

            bedrooms = st.number_input(
                "Bedrooms",
                min_value=0,
                max_value=15,
                value=int(row["BedroomAbvGr"]),
                key=f"bedrooms_{widget_key}"
            )

        with c3:

            full_baths = st.number_input(
                "Full Bathrooms",
                min_value=0,
                max_value=10,
                value=int(row["FullBath"]),
                key=f"full_bath_{widget_key}"
            )

            half_baths = st.number_input(
                "Half Bathrooms",
                min_value=0,
                max_value=10,
                value=int(row["HalfBath"]),
                key=f"half_bath_{widget_key}"
            )

            neighborhoods = sorted(
                train_df["Neighborhood"]
                .dropna()
                .unique()
                .tolist()
            )

            neighborhood = st.selectbox(
                "Neighborhood",
                options=neighborhoods,
                index=neighborhoods.index(
                    row["Neighborhood"]
                ),
                key=f"neighborhood_{widget_key}"
            )

        st.subheader("Additional Reference Characteristics")

        a, b, c = st.columns(3)

        a.metric(
            "Year Built",
            int(row["YearBuilt"])
        )

        b.metric(
            "Garage Capacity",
            f"{int(row['GarageCars'])} cars"
        )

        c.metric(
            "Basement Area",
            f"{row['TotalBsmtSF']:,.0f} sq ft"
        )

        submitted = st.form_submit_button(
            "Estimate Property Value",
            type="primary"
        )

    if submitted:

        property_data = reference.copy()

        updates = {
            "OverallQual": overall_quality,
            "OverallCond": overall_condition,
            "LotArea": lot_area,
            "1stFlrSF": first_floor,
            "2ndFlrSF": second_floor,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_baths,
            "HalfBath": half_baths,
            "Neighborhood": neighborhood
        }

        # Maintain consistency between floor areas
        # and above-ground living area.
        updates["GrLivArea"] = (
            first_floor
            + second_floor
            + row["LowQualFinSF"]
        )

        for column, value in updates.items():
            property_data[column] = value

        prediction = float(
            model.predict(property_data)[0]
        )

        if not np.isfinite(prediction):
            st.error("The model returned an invalid prediction.")
            return

        reference_prediction = float(
            model.predict(reference)[0]
        )

        st.session_state["valuation"] = {
            "reference_index": reference_index,
            "property_data": property_data,
            "prediction": prediction,
            "reference_prediction": reference_prediction
        }

    result = st.session_state.get("valuation")

    if (
        result is not None
        and result["reference_index"] == reference_index
    ):

        st.divider()

        st.subheader("Estimated Property Value")

        prediction = result["prediction"]
        reference_prediction = result["reference_prediction"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Estimated Sale Price",
            format_currency(prediction)
        )

        c2.metric(
            "Reference Model Price",
            format_currency(reference_prediction)
        )

        c3.metric(
            "Estimated Change",
            f"${prediction - reference_prediction:+,.0f}"
        )

        st.caption(
            "The difference compares two model predictions. "
            "It is not a guaranteed return on home improvements."
        )

        st.divider()

        st.subheader("Why Did the Model Predict This Price?")

        show_local_explanation(
            model,
            result["property_data"]
        )

        prediction_export = (
            result["property_data"].copy()
        )

        prediction_export["Predicted_SalePrice"] = prediction

        st.download_button(
            "Download Prediction Report",
            data=prediction_export.to_csv(index=False),
            file_name="property_prediction.csv",
            mime="text/csv"
        )


def model_performance(metadata, evaluation):

    st.header("Model Performance")

    metrics = evaluation["Test_Metrics"]

    a, b, c, d = st.columns(4)

    a.metric(
        "Test R²",
        f"{metrics['R2']:.4f}"
    )

    b.metric(
        "Test RMSE",
        format_currency(metrics["RMSE"])
    )

    c.metric(
        "Test MAE",
        format_currency(metrics["MAE"])
    )

    d.metric(
        "Test MAPE",
        f"{metrics['MAPE_Percent']:.2f}%"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Training Samples",
        evaluation["Training_Samples"]
    )

    b.metric(
        "Holdout Test Samples",
        evaluation["Test_Samples"]
    )

    c.metric(
        "RMSE Reduction vs. Baseline",
        f"{evaluation['RMSE_Improvement_Percent']:.2f}%"
    )

    st.divider()

    st.subheader("Regression Model Leaderboard")

    comparison = load_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    columns = [
        "Rank",
        "Model",
        "CV_MAE",
        "CV_RMSE",
        "CV_R2",
        "Fit_Time_Seconds"
    ]

    st.dataframe(
        comparison[columns].round(4),
        hide_index=True
    )

    show_figure("06_model_comparison.png")
    show_figure("07_generalization_gap.png")

    st.subheader("Hyperparameter Optimization")

    st.write(
        f"Evaluated configurations: "
        f"{metadata['Evaluated_Configurations']}"
    )

    tuning = load_csv(
        REPORT_DIR / "tuning_leaderboard.csv"
    )

    st.dataframe(
        tuning.drop(
            columns=["Best_Parameters"],
            errors="ignore"
        ).round(4),
        hide_index=True
    )

    show_figure("08_target_transformation.png")
    show_figure("09_hyperparameter_optimization.png")

    st.subheader("Holdout Test Diagnostics")

    show_figure("10_prediction_diagnostics.png")
    show_figure("11_price_segment_performance.png")
    show_figure("12_baseline_comparison.png")

    st.subheader("Limitations")

    st.warning(
        "The model was trained on historical sales in Ames, Iowa. "
        "It is not validated for current real estate markets "
        "or other geographic regions. Predictions are less "
        "reliable for underrepresented price segments."
    )


def explainability_page():

    st.header("Explainable Artificial Intelligence")

    st.write(
        "TreeSHAP provides global and individual explanations "
        "of the fitted XGBoost regression model."
    )

    importance = load_csv(
        REPORT_DIR / "shap_feature_importance.csv"
    )

    st.subheader("Global Feature Importance")

    st.dataframe(
        importance.head(15).round(2),
        hide_index=True
    )

    show_figure("13_shap_feature_importance.png")

    st.subheader("SHAP Summary")

    show_figure("14_shap_beeswarm.png")

    st.subheader("Individual Prediction Explanation")

    individual = load_json(
        REPORT_DIR / "individual_explanation.json"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Property ID",
        individual["House_Id"]
    )

    c2.metric(
        "Predicted Price",
        format_currency(individual["Predicted_Price"])
    )

    c3.metric(
        "Actual Price",
        format_currency(individual["Actual_Price"])
    )

    st.caption(
        "Representative training example, not a holdout evaluation."
    )

    show_figure("15_shap_waterfall.png")


def batch_prediction(model, metadata, train_df):

    st.header("Batch Property Prediction")

    st.write(
        "Upload a CSV file containing housing features "
        "to generate multiple predictions at once."
    )

    features = metadata["Input_Features"]

    template = train_df[features].head(5)

    st.download_button(
        "Download Example Input CSV",
        data=template.to_csv(index=False),
        file_name="example_properties.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload property data",
        type=["csv"]
    )

    if uploaded_file is None:
        return

    try:

        data = pd.read_csv(
            BytesIO(uploaded_file.getvalue())
        )

        if data.empty:
            st.error("The uploaded CSV is empty.")
            return

        if len(data) > 5000:
            st.error(
                "Please upload a maximum of 5,000 rows."
            )
            return

        if "Id" in features and "Id" not in data.columns:
            data["Id"] = np.arange(1, len(data) + 1)

        missing_columns = [
            column for column in features
            if column not in data.columns
        ]

        if missing_columns:

            st.error(
                "Required columns are missing: "
                + ", ".join(missing_columns)
            )

            return

        X = data[features].copy()

        numeric_columns = (
            train_df[features]
            .select_dtypes(include="number")
            .columns
        )

        for column in numeric_columns:
            X[column] = pd.to_numeric(
                X[column],
                errors="raise"
            )

        with st.spinner("Generating predictions..."):

            predictions = model.predict(X)

        if not np.isfinite(predictions).all():
            st.error("Invalid predictions detected.")
            return

        results = data.copy()

        results["Predicted_SalePrice"] = np.round(
            predictions,
            2
        )

        st.success(
            f"Generated {len(results):,} predictions."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Properties",
            len(results)
        )

        c2.metric(
            "Average Predicted Price",
            format_currency(predictions.mean())
        )

        c3.metric(
            "Median Predicted Price",
            format_currency(np.median(predictions))
        )

        st.dataframe(
            results,
            hide_index=True
        )

        st.download_button(
            "Download Predictions",
            data=results.to_csv(index=False),
            file_name="batch_predictions.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(
            f"Unable to process the uploaded CSV: {error}"
        )


def main():

    st.title("Real Estate Intelligence")

    st.markdown(
        "##### Machine Learning · Predictive Analytics · Explainable AI"
    )

    st.caption(
        "End-to-end regression system built on the "
        "Ames Housing dataset."
    )

    try:

        model = load_model()

        metadata = load_json(
            MODEL_DIR / "model_metadata.json"
        )

        evaluation = load_json(
            REPORT_DIR / "final_evaluation.json"
        )

        train_df = load_csv(TRAIN_PATH)

    except FileNotFoundError:

        st.error(
            "Required model or data artifacts are missing. "
            "Run the project training and evaluation pipeline first."
        )

        st.stop()

    with st.sidebar:

        st.header("Project Overview")

        st.metric(
            "Selected Model",
            metadata["Model"]
        )

        st.metric(
            "Holdout Test R²",
            f"{evaluation['Test_Metrics']['R2']:.4f}"
        )

        st.metric(
            "Models Benchmarked",
            9
        )

        st.metric(
            "Tuning Configurations",
            metadata["Evaluated_Configurations"]
        )

        st.divider()

        st.markdown(
            """
            **Technology Stack**

            - Python
            - Pandas & NumPy
            - Scikit-learn
            - XGBoost
            - TreeSHAP
            - Streamlit
            """
        )

        st.divider()

        st.caption(
            "Educational machine learning project. "
            "Not a professional real estate appraisal tool."
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Price Estimator",
        "Model Performance",
        "Explainable AI",
        "Batch Prediction"
    ])

    with tab1:
        price_estimator(
            model,
            metadata,
            train_df
        )

    with tab2:
        model_performance(
            metadata,
            evaluation
        )

    with tab3:
        explainability_page()

    with tab4:
        batch_prediction(
            model,
            metadata,
            train_df
        )

    st.divider()

    st.caption(
        "Real Estate Intelligence | "
        "End-to-End Machine Learning System"
    )


if __name__ == "__main__":
    main()

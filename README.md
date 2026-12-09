# Real Estate Intelligence — House Price Prediction

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)

An end-to-end machine learning project for residential property
price prediction, combining exploratory data analysis, feature
engineering, regression model benchmarking, hyperparameter
optimization, explainable AI, and an interactive web application.

## Key Results

| Metric | Result |
|---|---:|
| Selected Model | XGBoost |
| Holdout Test R² | **0.9144** |
| Holdout Test MAE | $15,322.19 |
| Holdout Test RMSE | $25,621.73 |
| Mean Absolute Percentage Error | 9.10% |
| Median Absolute Error | $9,554.16 |
| RMSE Reduction vs. Baseline | **70.76%** |
| Predictions Within 10% of Actual Price | 72.95% |
| Predictions Within 20% of Actual Price | 90.41% |

All holdout metrics were calculated on 292 unseen housing
samples, excluded from model training and hyperparameter selection.

## Interactive Web Application

The Streamlit dashboard provides four main modules:

- **Price Estimator:** Interactive property valuation using
  customizable reference property characteristics.
- **Model Performance:** Regression benchmarks, optimization
  results, and holdout test diagnostics.
- **Explainable AI:** Global and individual TreeSHAP explanations.
- **Batch Prediction:** CSV-based inference with downloadable results.

![Dashboard](assets/dashboard.png)

![Individual Prediction](assets/prediction.png)

## Dataset

The project uses the Ames Housing dataset, obtained through OpenML.

- Total observations: 1,460
- Training observations: 1,168 (80%)
- Holdout test observations: 292 (20%)
- Original predictive features: 79
- Numerical features: 36
- Categorical features: 43
- Engineered features: 8
- Final encoded features: 333
- Target variable: `SalePrice`

Dataset: [Ames Housing on OpenML](https://www.openml.org/d/42165)

## Machine Learning Architecture

```mermaid
flowchart TD
    A[Raw Ames Housing Dataset] --> B[Train-Test Split]
    B --> C[Training Dataset]
    B --> D[Holdout Test Dataset]
    C --> E[Exploratory Data Analysis]
    E --> F[Feature Engineering]
    F --> G[Preprocessing Pipeline]
    G --> H[9 Regression Models]
    H --> I[5-Fold Cross-Validation]
    I --> J[Hyperparameter Optimization]
    J --> K[Selected XGBoost Pipeline]
    K --> L[Final Evaluation]
    D --> L
    K --> M[TreeSHAP Explainability]
    K --> N[Streamlit Application]
    M --> N
```

## Exploratory Data Analysis

EDA was performed on the training dataset to investigate:

- Target distribution and skewness
- Missing values and structural missingness
- Numerical feature correlations
- Property characteristics and sale price relationships
- Neighborhood-level price differences

### Target Distribution

![Target Distribution](reports/figures/01_target_distribution.png)

### Feature Correlations

![Correlation Heatmap](reports/figures/03_correlation_heatmap.png)

## Feature Engineering and Preprocessing

Eight domain-specific features were constructed:

| Feature | Description |
|---|---|
| TotalSF | Combined basement and floor area |
| HouseAge | Property age at the time of sale |
| YearsSinceRemodel | Time since the last renovation |
| TotalBathrooms | Weighted total bathroom count |
| TotalPorchSF | Combined porch area |
| HasGarage | Garage availability indicator |
| HasBasement | Basement availability indicator |
| HasFireplace | Fireplace availability indicator |

The preprocessing pipeline includes:

- Structural missing value handling
- Median imputation for numerical variables
- Most-frequent imputation for categorical variables
- One-hot encoding with unknown category handling
- Optional numerical standardization
- Removal of non-predictive property identifiers

Preprocessing and model training are integrated into reusable
Scikit-learn pipelines. Learned preprocessing parameters are
fitted independently within each cross-validation training fold.

## Regression Model Benchmark

Nine regression models were evaluated using identical
5-fold cross-validation splits.

| Rank | Model | CV MAE | CV RMSE | CV R² |
|---:|---|---:|---:|---:|
| 1 | **XGBoost** | **$14,646** | **$25,707** | **0.8864** |
| 2 | Gradient Boosting | $15,182 | $26,019 | 0.8830 |
| 3 | Random Forest | $17,068 | $28,672 | 0.8594 |
| 4 | Lasso | $16,813 | $31,757 | 0.8242 |
| 5 | Ridge | $18,394 | $31,910 | 0.8247 |
| 6 | Decision Tree | $24,206 | $38,150 | 0.7544 |
| 7 | Linear Regression | $20,123 | $41,287 | 0.6798 |
| 8 | Polynomial Ridge | $19,793 | $42,054 | 0.6925 |
| 9 | Baseline | $56,318 | $77,160 | -0.0016 |

![Model Comparison](reports/figures/06_model_comparison.png)

![Generalization Gap](reports/figures/07_generalization_gap.png)

## Hyperparameter Optimization

XGBoost and Gradient Boosting were selected for further
optimization based on their cross-validation performance.

- 52 candidate configurations
- 260 cross-validation model fits
- Raw and log-transformed target comparison
- Reproducible parameter sampling
- RMSE-based model selection

The original XGBoost configuration remained the strongest
among the evaluated candidates. Gradient Boosting achieved
a modest improvement after optimization.

The original target scale was retained because it produced
the best evaluated RMSE.

![Optimization Results](reports/figures/09_hyperparameter_optimization.png)

## Final Holdout Evaluation

The selected XGBoost pipeline was fitted on the complete
training dataset and evaluated on the independent holdout set.

| Metric | Cross-Validation | Holdout Test |
|---|---:|---:|
| MAE | $14,645.81 | $15,322.19 |
| RMSE | $25,706.95 | $25,621.73 |
| R² | 0.8864 | 0.9144 |

The final model reduced holdout RMSE by 70.76% relative
to a mean-price baseline.

![Prediction Diagnostics](reports/figures/10_prediction_diagnostics.png)

![Baseline Comparison](reports/figures/12_baseline_comparison.png)

## Explainable AI with TreeSHAP

TreeSHAP was applied to 300 sampled training observations
to investigate the fitted model's prediction behavior.

The five most influential encoded features were:

| Feature | Mean Absolute SHAP Contribution |
|---|---:|
| TotalSF | $21,956.78 |
| OverallQual | $17,536.56 |
| TotalBathrooms | $3,838.03 |
| YearBuilt | $3,464.01 |
| OverallCond | $3,334.07 |

The maximum observed difference between reconstructed
SHAP predictions and model predictions was approximately
$0.39.

### Global Feature Importance

![SHAP Importance](reports/figures/13_shap_feature_importance.png)

### SHAP Summary

![SHAP Beeswarm](reports/figures/14_shap_beeswarm.png)

### Individual Prediction Explanation

![SHAP Waterfall](reports/figures/15_shap_waterfall.png)

SHAP values explain model behavior and should not be
interpreted as causal effects on property prices.

## Project Structure

```text
house-price-prediction/
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── dashboard.png
│   ├── prediction.png
│   └── model_performance.png
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── tuning_experiments.csv
│   ├── final_evaluation.json
│   └── shap_feature_importance.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── Exploratory_Data_Analysis.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── tune.py
│   ├── evaluate.py
│   └── explain.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Dataset files and serialized model artifacts are generated
locally and excluded from Git version control.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/kerembilgegedik-07/house-price-prediction.git
cd house-price-prediction
```

### 2. Create a virtual environment

Python 3.14 was used for local development.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the machine learning pipeline

```bash
python -m src.data_loader
python -m src.Exploratory_Data_Analysis
python -m src.preprocessing
python -m src.train
python -m src.tune
python -m src.evaluate
python -m src.explain
```

The pipeline downloads the dataset, trains the regression
models, saves the selected model, and generates analytical
reports and visualizations.

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP, TreeSHAP |
| Data Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

## Limitations

- The dataset represents historical residential sales in
  Ames, Iowa, rather than current global real estate markets.
- The model has higher relative prediction errors for
  lower-priced and exceptionally expensive properties.
- Only three holdout observations were priced above $500,000,
  limiting conclusions about this segment.
- Hyperparameter optimization explores a finite candidate space
  and does not guarantee a globally optimal configuration.
- Interactive property modifications retain unedited reference
  features and may not represent fully realistic properties.
- Cross-platform compatibility has not been independently verified.

This application is intended for educational and analytical
purposes, not professional property appraisal.

## Future Improvements

- Automated testing and continuous integration
- Docker-based deployment
- Prediction intervals and uncertainty quantification
- External dataset validation
- Cloud deployment

## Author

**Kerem Bilge Gedik**

Computer Engineering — Boğaziçi University

[GitHub Profile](https://github.com/kerembilgegedik-07)

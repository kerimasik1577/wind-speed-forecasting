# wind-speed-forecasting
# 🌀 High-Resolution Wind Speed Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Prophet](https://img.shields.io/badge/Model-Meta_Prophet-green.svg)](https://facebook.github.io/prophet/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning pipeline comparing **Gradient Boosting (XGBoost)**, **Baseline Persistence**, and **Additive Seasonal Models (Meta Prophet)** on 4-second resolution wind speed dynamics.

---

## 📌 Executive Summary & Key Findings
- **XGBoost Performance:** Achieved an outstanding **90.93% R² score** on test data by capturing domain-specific autocorrelation lag features (`lag_1`, `rolling_mean_3`).
- **Autocorrelation Dominance:** Feature importance analysis revealed that over **99% of the predictive weight** belongs to short-term past observations, proving that high-frequency wind velocity is heavily autoregressive rather than purely calendar-seasonal.
- **Robust Validation:** Evaluated using Expanding Window `TimeSeriesSplit` cross-validation to ensure zero data leakage across chronological folds.

---

## 📊 Model Benchmarking

| Model Architecture | Feature Approach | Test Strategy | RMSE | MAE | R² Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost Regressor** | Lags + Rolling Stats | Train/Test Split | **0.67** | **0.29** | **90.93%** |
| **Naïve Baseline ($t-1$)** | Persistence ($y_t = y_{t-1}$) | 1-Step Ahead | **0.44** | **0.12** | N/A |
| **XGBoost (Cross-Val)** | Lags + Rolling Stats | 5-Fold `TimeSeriesSplit` | **0.70** | **0.31** | N/A |
| **Meta Prophet** | Hourly Resampled Additive | Resampled Split | **33.92** | **30.45** | N/A |

---

## 📈 Key Visualizations

### 1. Feature Importance Analysis
Short-term lag features (`lag_1`, `rolling_mean_3`, `lag_2`) dominate the decision trees, confirming the strong physical momentum in high-frequency wind systems.
![Feature Importance](images/feature_importance.png)

### 2. Model Predictions vs Actual Values
Visual comparison of predicted wind speeds versus actual target values over the test horizon.
![Model Comparison](images/model_comparison.png)

### 3. Residual Diagnostics
Error distribution analysis showing homoscedasticity and zero-mean error centered around predictions.
![Residual Analysis](images/residual_analysis.png)

---

## 🛠️ Project Structure & How to Run

### Repository Structure
```text
wind-speed-forecasting/
├── data/
│   └── wind_4_seconds_dataset.tsf
├── notebooks/
│   └── 01_wind_speed_forecasting.ipynb
├── images/
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── residual_analysis.png
├── outputs/
│   └── predictions.csv
├── requirements.txt
└── README.md

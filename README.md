# Bike Sharing Analysis and Forecasting

## Overview

This project analyzes bike rental data from the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset). The goal is to:

1. Explore and understand factors influencing daily bike rentals.
2. Build machine learning models to predict daily rentals.
3. Perform time series forecasting of bike rentals for future planning.
4. Evaluate model performance and interpret feature importance.

---

## Dataset

- **Source:** UCI Machine Learning Repository – Bike Sharing Dataset
- **Period:** Two years of daily bike rental counts
- **Key Features:**
  - `cnt`: Total bike rentals (target)
  - `season`, `holiday`, `workingday`, `temp`, `atemp`, `windspeed`
  - Cyclical time features: `dayofweek_sin/cos`, `month_sin/cos`
- **Data Processing:**  
  - Cyclical features encoded using sine and cosine to capture week/month cycles.
  - Features scaled (numerical vs categorical) for model training.

---

## Machine Learning Models

### 1. Feature Engineering
- Encoded cyclical features for day-of-week and month.
- Scaled numerical and categorical features separately.
- Selected features: `season`, `holiday`, `workingday`, `temp`, `atemp`, `windspeed`, `year`, `dayofweek_sin`, `dayofweek_cos`, `month_sin`, `month_cos`.

### 2. Models
- **Ridge Regression** – captures linear relationships.
- **Random Forest Regressor** – captures non-linear patterns.
- **XGBoost Regressor** – gradient boosting for robust predictions.
- **Voting Regressor** – combines Ridge, Random Forest, and XGBoost to improve performance.

### 3. Model Tuning
- Used `GridSearchCV` to find optimal hyperparameters:
  - `Ridge alpha`, `RandomForest n_estimators`, `XGBoost learning_rate`, `max_depth`, `n_estimators`.
- Selected the best combination by **R2** using time-ordered cross-validation (`TimeSeriesSplit`), then scored it on the final 20% of days.

### 4. Performance
| Model | Validation R2 |
|---|---|
| Voting | 0.56 |
| Random Forest | 0.54 |
| XGBoost | 0.54 |
| Ridge | 0.50 |

Permutation importance ranks `atemp`, `temp` and `season` highest. `temp` and `atemp` are strongly correlated, so read them together.

### 5. Tools
- Python, Pandas, Numpy
- Scikit-learn, XGBoost
- Matplotlib/Seaborn for visualization

---

## Time Series Forecasting

### 1. Prophet Model
- Used Facebook Prophet to forecast bike rentals.
- Included additional regressors: `holiday`, `workingday`, `temp`, `windspeed`.
- Incorporated seasonal patterns with weekly and yearly seasonality.

### 2. Train/Test Split
- The last 30 days are held out, so the model is tested on dates after its training data.
- Metrics on test set:
  - **MAE:** 1,414  
  - **RMSE:** 1,872

December holidays make this a hard month, and two years of data is too little to learn yearly seasonality well.

### 3. Future Forecast
- Forecasted **365 days into the future**.
- Holiday and working day effects distributed based on the available 2 years
- Continuous regressors (`temp`, `windspeed`) set to historical averages, not seasonal.

### 4. Temperature Forecast (Separate Model)
- Forecasted future temperature using Prophet.

## Exploratory Data Analysis (EDA)

- Visualized bike rentals vs temperature, windspeed, and time of year.
- Trendlines fitted to key relationships.
- Observed seasonal and weekly cycles in rentals.
- Highlighted peaks during warmer months.

---

## Visualizations

1. **ML Feature Importance** – bar chart of most influential features.
2. **Rental vs Temperature** – scatter plots with trendline.
3. **Forecast Plot** – Prophet forecast with historical and test data.
4. **Temperature Forecast** – 365-day forecast for temperature trends.

---

## Key Takeaways

- Temperature and season have the strongest impact on rentals.
- The Voting Regressor scored slightly higher than any single model.
- Prophet provides interpretable forecasts and highlights seasonal trends.
- Integrating ML and time series forecasting gives planning insights, though accuracy is limited with two years of data.

---

## Future Work

- Include weather forecasts (temperature, windspeed) for improved 365-day rentals forecast.
- Explore more granular time features (hourly rentals if available).
- Use advanced ensemble techniques or deep learning for better performance.
- Consider external factors: events, bike station locations, promotions.



> The slide deck shows results from an earlier version of the notebook; the notebook and this README are current.

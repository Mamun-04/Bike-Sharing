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
- Selected features: `season`, `holiday`, `workingday`, `temp`, `atemp`, `windspeed`, `dayofweek_sin`, `dayofweek_cos`, `month_sin`, `month_cos`.

### 2. Models
- **Ridge Regression** – captures linear relationships.
- **Random Forest Regressor** – captures non-linear patterns.
- **XGBoost Regressor** – gradient boosting for robust predictions.
- **Voting Regressor** – combines Ridge, Random Forest, and XGBoost to improve performance.

### 3. Model Tuning
- Used `GridSearchCV` to find optimal hyperparameters:
  - `Ridge alpha`, `RandomForest n_estimators`, `XGBoost learning_rate`, `max_depth`, `n_estimators`.
- Selected the best combination based on **R2 score** on validation set.

### 4. Performance
- **Validation MSE:** 1,562,751  
- **Validation R2:** 0.5553  
- Feature importance highlights:
  - `temp`, `month_sin`, `atemp`, `holiday`, `season` are most influential.

### 5. Tools
- Python, Pandas, Numpy
- Scikit-learn, XGBoost
- Matplotlib/Seaborn for visualization

---

## Time Series Forecasting

### 1. Prophet Model
- Used Facebook Prophet to forecast bike rentals.
- Included additional regressors: `holiday`, `workingday`, `temp`, `atemp`, `windspeed`.
- Incorporated seasonal patterns with weekly and yearly seasonality.

### 2. Train/Test Split
- Random 30-day test set from historical data to evaluate predictive performance.
- Metrics on test set:
  - **MAE:** 631.24  
  - **MSE:** 584175.13

### 3. Future Forecast
- Forecasted **365 days into the future**.
- Holiday and working day effects distributed based on the available 2 years
- Continuous regressors (`temp`, `atemp`, `windspeed`) set to historical averages, not seasonal.

### 4. Temperature Forecast (Separate Model)
- Forecasted future temperature using Prophet.

## Exploratory Data Analysis (EDA)

- Visualized bike rentals vs temperature, windspeed, and time of year.
- Trendlines fitted to key relationships.
- Observed seasonal and weekly cycles in rentals.
- Highlighted peaks during warmer months and holidays.

---

## Visualizations

1. **ML Feature Importance** – bar chart of most influential features.
2. **Rental vs Temperature** – scatter plots with trendline.
3. **Forecast Plot** – Prophet forecast with historical and test data.
4. **Temperature Forecast** – 365-day forecast for temperature trends.

---

## Key Takeaways

- Temperature, month, and holiday/workingday have the strongest impact on rentals.
- Combining models (Voting Regressor) improved consistency and predictive power.
- Prophet provides interpretable forecasts and highlights seasonal trends.
- Integrating ML and time series forecasting gives both predictive accuracy and planning insights.

---

## Future Work

- Include weather forecasts (temperature, windspeed) for improved 365-day rentals forecast.
- Explore more granular time features (hourly rentals if available).
- Use advanced ensemble techniques or deep learning for better performance.
- Consider external factors: events, bike station locations, promotions.



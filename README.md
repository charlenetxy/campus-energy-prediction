# Predicting Campus Energy Consumption

A machine learning pipeline developed during a datathon to predict a campus facility's energy use from historical usage, environmental conditions and building information. While entered as part of a team, this repository represents my independent modelling pipeline.

Tools: Python (pandas, NumPy, scikit-learn, Matplotlib).

## Dataset
Provided by the datathon. The training set consists of 8,000 observations spanning one year across 8 building types, with energy consumption values ranging from 0 to 140.

## Methodology

### 1. Data Cleaning & Imputation
* Sorted observations chronologically within each building and applied linear interpolation, with boundary handling for missing values at the start and end of the series.

### 2. Exploratory Data Analysis (EDA)
* Distribution of energy usage
* Energy usage by building type
* Usage by hour, weekdays vs weekends (weekends had a much lower peak as expected)
* Usage by month
* Usage against temperature, occupancy and previous usage
* Correlation of all numerical variables with energy usage

![Average energy usage by hour, weekdays vs weekends](images/By_Hour.png)

*[Weekday usage rises through the morning and peaks in the early afternoon, while weekend usage stays flat and much lower at its peak.]*

### 3. Validation Strategy & Modelling
* Used a strict chronological split, with **January–October** for training and **November–December** for validation to simulate real-world forecasting and prevent future data leakage.
* Compared linear regression, decision tree, random forest and gradient boosting against a mean-prediction baseline.

## Results
Validation performance (November to December):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear regression | 3.573 | 2.750 | 0.959 |
| Gradient boosting | 3.756 | 2.924 | 0.955 |
| Random forest | 3.757 | 2.924 | 0.955 |
| Decision tree | 4.360 | 3.347 | 0.939 |
| Mean baseline | 17.891 | 14.670 | -0.020 |

Linear regression achieved the strongest validation performance, with the two tree ensembles close behind. All four models were far better than the baseline, reducing RMSE by ~80%. On the competition's hidden test set, this pipeline achieved an RMSE of approximately 3-4, which was close to other teams' results.

## Reflection
* With scores this close, the differences may be due to chance, but I can't confirm that without the test data.
* A single chronological split was used, so the validation set only covered November and December and does not show how the models behave across seasons. Techniques such as time-series cross-validation could be used for a more reliable comparison.
* Future work could also include lag and rolling-window features, systematic hyperparameter tuning, regularised linear models (Ridge/Lasso) and tuned boosting frameworks (LightGBM/XGBoost).

## Files
* [Code (notebook)](campus_energy_consumption.ipynb)

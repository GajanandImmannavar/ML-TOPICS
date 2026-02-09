###############################################################
#        SALARY PREDICTION USING LINEAR REGRESSION
#        COMPLETE BEGINNER → ADVANCED NOTES
###############################################################

###############################################################
# ✅ MACHINE LEARNING WORKFLOW USED IN THIS CODE
###############################################################

# 1. Import Libraries
# 2. Load Dataset
# 3. Understand Data
# 4. Data Preprocessing
# 5. Train-Test Split
# 6. Train Model
# 7. Extract Equation
# 8. Prediction
# 9. Model Evaluation
# 10. Visualization
# 11. Feature Correlation


###############################################################
# ✅ IMPORT LIBRARIES
###############################################################

import pandas as pd
# Library: Pandas
# Purpose: Handle datasets in table format (DataFrame).
# Why used: Almost every ML project begins with data loading.
# If removed: Cannot read CSV → project fails.

import numpy as np
# Library: NumPy
# Purpose: Fast mathematical operations.
# Used later for np.mean().
# If removed: Mathematical calculations will fail.

import matplotlib.pyplot as plt
# Library: Matplotlib
# Purpose: Create graphs and visualizations.
# Why important: ML Engineers ALWAYS visualize predictions.
# If removed: No graphs.

from sklearn.model_selection import train_test_split
# Library: Scikit-Learn
# Purpose: Splits data into training and testing sets.

# WHY IMPORTANT?
# Training Data → model learns patterns.
# Testing Data → checks real-world performance.

# Without splitting:
# Model memorizes data → OVERFITTING.

# Parameters:
# test_size=0.2 → 20% testing
# train_size=0.8 → 80% training
# random_state=42 → ensures SAME split every run.

# WHY random_state?
# Without it, accuracy changes every run.
# Production ML systems require reproducibility.

from sklearn.linear_model import LinearRegression
# Purpose: Creates Linear Regression model.

# MODEL FORMULA:
# Salary = m * YearsExperience + b
# m = slope (salary increase per year)
# b = intercept (base salary)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# Used to evaluate model performance.


###############################################################
# ✅ DATA LOADING
###############################################################

data = pd.read_csv("salary_data.csv")

# Function: read_csv(filepath)
# Returns: DataFrame

# Real-world usage:
# Used in finance, healthcare, e-commerce pipelines.

# If removed:
# No dataset → No ML.


###############################################################
# ✅ DATA UNDERSTANDING
###############################################################

print(data.head())
# Shows first 5 rows.
# Ensures dataset loaded correctly.

print(data.shape)
# Returns (rows, columns)
# Example: (30,2)

print(data.dtypes)
# Shows data types.
# ML models ONLY understand numbers.

print(data.isnull().sum())
# Checks missing values.
# Missing data causes biased predictions.

print(data.describe())
# Shows:
# mean, min, max, std deviation.
# Helps detect outliers.


###############################################################
# ✅ DATA PREPROCESSING
###############################################################

X = data[["YearsExperience"]]
# Feature (input)

Y = data["Salary"]
# Target (output)

# Model learns:
# Experience → Salary


###############################################################
# ✅ TRAIN TEST SPLIT
###############################################################

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    train_size=0.8,
    random_state=42
)

# OVERFITTING:
# Model memorizes training data.
# High training accuracy, low testing accuracy.

# UNDERFITTING:
# Model too simple.
# Poor performance everywhere.


###############################################################
# ✅ MODEL TRAINING
###############################################################

model = LinearRegression()

model.fit(X_train, Y_train)

# What happens internally?
# Model finds BEST FIT LINE using Least Squares.

# FORMULA:
# Minimize Σ (Actual - Predicted)^2


###############################################################
# ✅ MANUAL SLOPE CALCULATION (IMPORTANT FOR INTERVIEWS)
###############################################################

# Sample Data:
# Experience | Salary
#     1      |   40
#     2      |   50
#     3      |   60

# Mean X = 2
# Mean Y = 50

# Slope (m):

# m = Σ((x-x̄)(y-ȳ)) / Σ((x-x̄)^2)

# = (-1 * -10) + (0*0) + (1*10)
# = 20 / 2
# = 10

# Intercept:
# b = 50 - (10*2)
# b = 30

# FINAL EQUATION:
# Salary = 10 * Experience + 30


###############################################################
# ✅ EXTRACT MODEL EQUATION
###############################################################

m = model.coef_[0]
b = model.intercept_

# coef_ → slope
# intercept_ → base value


###############################################################
# ✅ PREDICTION
###############################################################

prediction = model.predict(X_test)

# Uses equation:
# Y = mX + b

# Returns array of predicted salaries.

# Real-world uses:
# House prices
# Sales forecasting
# Insurance risk prediction


###############################################################
# ✅ MODEL EVALUATION
###############################################################

###############################################################
# MEAN ERROR (ME)
###############################################################

me = np.mean(prediction - Y_test)

# Formula:
# ME = Average(predicted - actual)

# Near zero → unbiased model.


###############################################################
# MEAN ABSOLUTE ERROR (MAE)
###############################################################

mae = mean_absolute_error(Y_test, prediction)

# Formula:
# MAE = Σ |Actual - Predicted| / n

# Example:
# Actual = 100
# Predicted = 110
# Error = 10

# Easy for business teams to understand.


###############################################################
# MEAN SQUARED ERROR (MSE)
###############################################################

mse = mean_squared_error(Y_test, prediction)

# Formula:
# MSE = Σ (error²) / n

# Penalizes large mistakes.
# Used in medical & financial ML.


###############################################################
# R-SQUARED (BEST METRIC)
###############################################################

r2 = r2_score(Y_test, prediction)

# Formula:
# R² = 1 - (SS_res / SS_tot)

# Interpretation:
# 0.90 → Excellent
# 0.70 → Good
# 0.50 → Weak
# <0.30 → Bad


###############################################################
# ✅ VISUALIZATION
###############################################################

plt.scatter(X_test, Y_test)
# Actual data points.

plt.plot(X_test, prediction)
# Regression line.

# Visualization helps detect:
# - Bad predictions
# - Outliers
# - Non-linear patterns


###############################################################
# ✅ FEATURE CORRELATION
###############################################################

correlation = data.corr(numeric_only=True)

# Range:
# +1 → strong positive
# -1 → strong negative
# 0 → no relationship

# Used for Feature Selection.

import seaborn as sns
sns.heatmap(correlation, annot=True)

# Heatmap visually shows important features.


###############################################################
# ✅ WHY TRAIN_TEST_SPLIT IS CRITICAL
###############################################################

# Without it:
# Model memorizes answers → fails in real world.

# Think:
# Teacher gives exam questions before exam.



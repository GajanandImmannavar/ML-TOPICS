import pandas as  pd
import numpy as np
import matplotlib.pyplot as   plt
from sklearn.model_selection import train_test_split
from sklearn .linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = pd.read_csv("salary_data.csv")
print("Data loaded successfully!")
print(data.head())
print("-------------------------------------------------")
print("No of rows and columns in the dataset:")
print(data.shape)
print("--------------------------------------------------")
print("Data types of each column:")
print(data.dtypes)
print("--------------------------------------------------")
print("Checking for missing values:")
print(data.isnull().sum())
print("--------------------------------------------------")
print("Summary statistics of the dataset:")
print(data.describe())
print("--------------------------------------------------")
print("DATA PREPROSESSING:")
X = data[["YearsExperience"]]
Y = data["Salary"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, train_size=0.8, random_state=42)
print("--------------------------------------------------")
print("Model training:")
model = LinearRegression()
model.fit(X_train, Y_train)
print("Model Evaluvation Manualy:")
m = model.coef_[0]
b = model.intercept_
print(f"Salary = {m:.2f} * YearsExperience + {b:.2f}")
print("--------------------------------------------------")
print("Model Evaluation using sklearn metrics:")
print("Coefficient (Slope):", model.coef_[0])
print("Intercept:", model.intercept_)
print("---------------------------------------------------")
print("Predict Targeted Values:")
prediction = model.predict(X_test)
results = pd.DataFrame({
    "Actual": Y_test, 
    "Predicted": prediction
    })
print(results)
print("---------------------------------------------------")
print("Evaluate model Performance(Mean Error (ME)):")
me = np.mean(prediction - Y_test)
print(me)
print("---------------------------------------------------")
print("Evaluate model Performance(Mean Absolute Error (MAE)):")
mae = mean_absolute_error(Y_test, prediction)
print(mae)
print("---------------------------------------------------")
print("Evaluate model Performance(Mean Squared Error (MSE)):")
mse = mean_squared_error(Y_test, prediction)
print(mse)
print("---------------------------------------------------")
print("Evaluate model Performance(R-squared (R²)):")
r2 = r2_score(Y_test, prediction)
print(r2)
print("---------------------------------------------------")
print("Visualize the results:")
plt.scatter(X_test, Y_test, color='blue', label='Actual')
plt.plot(X_test, prediction, color='red', label='Predicted')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Actual vs Predicted Salary')
plt.legend()
plt.show()

print("--------------------------------------------------")
print("FEATURE SELECTION USING CORRELATION:")

correlation = data.corr(numeric_only=True)

print(correlation)

import seaborn as sns
plt.figure(figsize=(6,4))
sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
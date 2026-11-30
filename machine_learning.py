# ==========================================
# AQI Prediction Model using Random Forest
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------
# Load Cleaned Dataset
# ------------------------------------------
df = pd.read_csv("cleaned_air_quality.csv")

print("Dataset Loaded Successfully")
print(df.head())

# ------------------------------------------
# Feature Selection
# ------------------------------------------
features = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene"
]

X = df[features]
y = df["AQI"]

print("\nSelected Features")
print(X.head())

print("\nTarget Variable")
print(y.head())

# ------------------------------------------
# Train-Test Split
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)

# ------------------------------------------
# Build Random Forest Model
# ------------------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")

# ------------------------------------------
# AQI Prediction
# ------------------------------------------
y_pred = model.predict(X_test)

prediction = pd.DataFrame({
    "Actual AQI": y_test.values,
    "Predicted AQI": np.round(y_pred,2)
})

print("\nFirst 10 Predictions")
print(prediction.head(10))

# ------------------------------------------
# Model Evaluation
# ------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== Model Performance ==========")
print("Mean Absolute Error (MAE):", round(mae,2))
print("Mean Squared Error (MSE):", round(mse,2))
print("Root Mean Squared Error (RMSE):", round(rmse,2))
print("R2 Score:", round(r2,4))

# ------------------------------------------
# Feature Importance
# ------------------------------------------
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(10,6))
plt.bar(importance["Feature"], importance["Importance"])
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ------------------------------------------
# Actual vs Predicted AQI
# ------------------------------------------
plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.title("Actual vs Predicted AQI")
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")

plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------------------
# Save Predictions
# ------------------------------------------
prediction.to_csv(
    "AQI_Predictions.csv",
    index=False
)

print("\nAQI_Predictions.csv saved successfully.")
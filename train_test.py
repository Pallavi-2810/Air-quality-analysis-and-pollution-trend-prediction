
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("cleaned_air_quality.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

# 2. Select input features
features = [
    "City",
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

# 3. Encode City and retain pollutant values
preprocessor = ColumnTransformer(
    transformers=[
        ("city", OneHotEncoder(handle_unknown="ignore"), ["City"])
    ],
    remainder="passthrough"
)

# 4. Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 6. Train model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 9. Save trained model
joblib.dump(model, "aqi_model.pkl")

print("\nAQI Model saved successfully!")

# 10. Save evaluation results
results = pd.DataFrame({
    "Actual AQI": y_test.values,
    "Predicted AQI": np.round(y_pred, 2)
})

results.to_csv("AQI_Predictions.csv", index=False)

print("Predictions saved successfully!")

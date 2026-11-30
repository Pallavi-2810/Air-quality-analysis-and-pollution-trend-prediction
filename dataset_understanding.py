
import pandas as pd
import numpy as np

# Define column names
columns = [
    "City",
    "Date",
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
    "Xylene",
    "AQI",
    "AQI_Bucket"
]

# Load dataset without treating first row as header
df = pd.read_csv(
    "Air_quality_analysis.csv",
    header=None,
    names=columns
)

# Display first five records
print(df.head())
print(df.info())
print(df.info())
# Convert Date column
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%d-%m-%Y"
)

print(df["Date"].dtype)
print(df[["City", "Date"]].head())
print("Duplicate records:", df.duplicated().sum())
pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene", "AQI"
]

for col in pollutants:
    print(col, ":", (df[col] < 0).sum())
    df["Year"] = df["Date"].dt.year

df["Month"] = df["Date"].dt.month_name()

df["Day"] = df["Date"].dt.day

print(df[["Date", "Year", "Month", "Day"]].head())
df.to_csv(
    "cleaned_air_quality.csv",
    index=False
)

print("Cleaned dataset saved successfully!")
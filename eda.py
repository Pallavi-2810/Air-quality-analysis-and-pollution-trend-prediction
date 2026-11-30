import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("cleaned_air_quality.csv")

# Display dataset
print(df.head())
# Calculate average AQI for each city
city_aqi = df.groupby("City")["AQI"].mean()

print("Average AQI of Each City:")
print(city_aqi)
plt.figure(figsize=(8, 5))

city_aqi.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Average AQI Comparison: Amaravati vs Mumbai")
plt.xlabel("City")
plt.ylabel("Average AQI")

plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# Calculate average PM2.5 and PM10 city-wise

pollutant_analysis = df.groupby("City")[
    ["PM2.5", "PM10"]
].mean()

print("Average PM2.5 and PM10 by City:")
print(pollutant_analysis)

plt.figure(figsize=(9, 5))

pollutant_analysis.plot(
    kind="bar",
    figsize=(9, 5),
    edgecolor="black"
)

plt.title("PM2.5 and PM10 Comparison Between Cities")
plt.xlabel("City")
plt.ylabel("Average Concentration")
plt.xticks(rotation=0)

plt.legend(title="Pollutants")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
print(pollutant_analysis)

# Select other important pollutants

other_pollutants = ["NO2", "SO2", "CO", "O3"]

# Calculate city-wise average
other_analysis = df.groupby("City")[other_pollutants].mean()

print("Average Concentration of Other Pollutants:")
print(other_analysis)

# Create 2x2 subplot layout
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for pollutant, ax in zip(other_pollutants, axes.flatten()):

    values = df.groupby("City")[pollutant].mean()

    values.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_title(f"Average {pollutant} by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Average Concentration")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.suptitle("Comparison of Air Pollutants Between Cities")
plt.tight_layout()
plt.show()
print(df["AQI_Bucket"].value_counts())

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="AQI_Bucket",
    hue="City"
)

plt.title("Air Quality Category Distribution")
plt.xlabel("AQI Category")
plt.ylabel("Number of Observations")
plt.xticks(rotation=30)

plt.tight_layout()
plt.show()

# Year-wise average AQI

yearly_aqi = df.groupby(
    ["Year", "City"]
)["AQI"].mean().reset_index()

print("Year-wise Average AQI:")
print(yearly_aqi)

plt.figure(figsize=(10, 5))

sns.lineplot(
    data=yearly_aqi,
    x="Year",
    y="AQI",
    hue="City",
    marker="o"
)

plt.title("Year-wise Average AQI Comparison")
plt.xlabel("Year")
plt.ylabel("Average AQI")
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# Monthly average AQI

monthly_aqi = df.groupby(
    ["Month", "City"]
)["AQI"].mean().reset_index()

# Set correct month order
month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_aqi["Month"] = pd.Categorical(
    monthly_aqi["Month"],
    categories=month_order,
    ordered=True
)

monthly_aqi = monthly_aqi.sort_values("Month")

print(monthly_aqi)

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=monthly_aqi,
    x="Month",
    y="AQI",
    hue="City",
    marker="o"
)

plt.title("Monthly Average AQI Comparison")
plt.xlabel("Month")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# Correlation heatmap

plt.figure(figsize=(14, 10))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("Correlation Heatmap of Air Quality Parameters",
          fontsize=15)

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="City",
    y="AQI",
    hue="City",
    legend=False
)

plt.title("AQI Distribution: Amaravati vs Mumbai")
plt.xlabel("City")
plt.ylabel("Air Quality Index")

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()

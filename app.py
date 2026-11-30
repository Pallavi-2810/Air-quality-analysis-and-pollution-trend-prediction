
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------
# LOAD MODEL AND DATASET
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("aqi_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_air_quality.csv")

model = load_model()
df = load_data()

features = [
    "City", "PM2.5", "PM10", "NO", "NO2",
    "NOx", "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

# --------------------------------
# HEADER
# --------------------------------

st.title("🌍 Air Quality Index Prediction System")

st.subheader(
    "Comparative Study of Amaravati and Mumbai"
)

st.caption(
    "Machine Learning Model: Random Forest Regression"
)

st.divider()

# --------------------------------
# NAVIGATION TABS
# --------------------------------

tab1, tab2 = st.tabs([
    "🔮 AQI Prediction",
    "📊 Data Science Dashboard"
])

# ================================================
# TAB 1: AQI PREDICTION
# ================================================

with tab1:

    st.header("Predict Air Quality Index")

    st.write(
        "Select a city and enter pollutant concentrations "
        "to estimate AQI."
    )

    with st.form("prediction_form"):

        city = st.selectbox(
            "Select City",
            ["Amaravati", "Mumbai"]
        )

        st.subheader("Enter Pollutant Values")

        col1, col2, col3 = st.columns(3)

        with col1:
            pm25 = st.number_input("PM2.5", min_value=0.0, value=50.0)
            pm10 = st.number_input("PM10", min_value=0.0, value=80.0)
            no = st.number_input("NO", min_value=0.0, value=10.0)
            no2 = st.number_input("NO2", min_value=0.0, value=20.0)

        with col2:
            nox = st.number_input("NOx", min_value=0.0, value=30.0)
            nh3 = st.number_input("NH3", min_value=0.0, value=10.0)
            co = st.number_input("CO", min_value=0.0, value=1.0)
            so2 = st.number_input("SO2", min_value=0.0, value=10.0)

        with col3:
            o3 = st.number_input("O3", min_value=0.0, value=20.0)
            benzene = st.number_input("Benzene", min_value=0.0, value=2.0)
            toluene = st.number_input("Toluene", min_value=0.0, value=5.0)
            xylene = st.number_input("Xylene", min_value=0.0, value=1.0)

        submitted = st.form_submit_button(
            "Predict AQI",
            type="primary"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "City": city,
            "PM2.5": pm25,
            "PM10": pm10,
            "NO": no,
            "NO2": no2,
            "NOx": nox,
            "NH3": nh3,
            "CO": co,
            "SO2": so2,
            "O3": o3,
            "Benzene": benzene,
            "Toluene": toluene,
            "Xylene": xylene
        }], columns=features)

        prediction = model.predict(input_data)[0]
        predicted_aqi = max(0, round(float(prediction), 2))

        if predicted_aqi <= 50:
            category = "Good"
        elif predicted_aqi <= 100:
            category = "Satisfactory"
        elif predicted_aqi <= 200:
            category = "Moderate"
        elif predicted_aqi <= 300:
            category = "Poor"
        elif predicted_aqi <= 400:
            category = "Very Poor"
        else:
            category = "Severe"

        st.success("AQI Prediction Completed!")

        c1, c2 = st.columns(2)

        c1.metric("Predicted AQI", predicted_aqi)
        c2.metric("Air Quality Category", category)

        st.info(
            "This is a machine learning estimate, "
            "not an official real-time CPCB AQI measurement."
        )

# ================================================
# TAB 2: DATA SCIENCE DASHBOARD
# ================================================

with tab2:

    st.header("Air Quality Analysis Dashboard")

    # --------------------------------
    # DATASET INFORMATION
    # --------------------------------

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", len(df))
    c2.metric("Total Cities", df["City"].nunique())
    c3.metric("Average AQI", round(df["AQI"].mean(), 2))

    st.divider()

    # --------------------------------
    # CITY-WISE AQI COMPARISON
    # --------------------------------

    st.subheader("1. Average AQI Comparison")

    city_aqi = df.groupby("City")["AQI"].mean()

    fig, ax = plt.subplots(figsize=(8, 4))

    city_aqi.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_title("Average AQI: Amaravati vs Mumbai")
    ax.set_xlabel("City")
    ax.set_ylabel("Average AQI")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(city_aqi.rename("Average AQI"))

    st.divider()

    # --------------------------------
    # PM2.5 AND PM10 COMPARISON
    # --------------------------------

    st.subheader("2. Pollutant Comparison")

    pollutant_analysis = df.groupby("City")[
        ["PM2.5", "PM10"]
    ].mean()

    fig, ax = plt.subplots(figsize=(8, 4))

    pollutant_analysis.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_title("Average PM2.5 and PM10")
    ax.set_xlabel("City")
    ax.set_ylabel("Average Concentration")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(pollutant_analysis)

    st.divider()

    # --------------------------------
    # MACHINE LEARNING EVALUATION
    # --------------------------------

    st.subheader("3. Random Forest Model Performance")

    X = df[features]
    y = df["AQI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", round(mae, 2))
    c2.metric("MSE", round(mse, 2))
    c3.metric("RMSE", round(rmse, 2))
    c4.metric("R² Score", round(r2, 4))

    st.caption(
        "Metrics are calculated on the 20% held-out test dataset."
    )

    st.divider()

    # --------------------------------
    # ACTUAL VS PREDICTED AQI
    # --------------------------------

    st.subheader("4. Actual vs Predicted AQI")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.6
    )

    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color="red",
        linestyle="--"
    )

    ax.set_title("Actual vs Predicted AQI")
    ax.set_xlabel("Actual AQI")
    ax.set_ylabel("Predicted AQI")
    ax.grid(True, linestyle="--", alpha=0.5)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # --------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------

    st.subheader("5. Feature Importance")

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": regressor.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        importance["Feature"],
        importance["Importance"]
    )

    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Features")
    ax.set_ylabel("Importance")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(importance, use_container_width=True)

    st.success("Dashboard loaded successfully!")

    st.caption(
        "Project: Comparative Study of Air Quality in "
        "Amaravati and Mumbai Using Data Science "
    )

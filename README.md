# Air-quality-analysis-and-pollution-trend-prediction

# Comparative Study of Air Quality in Amaravati and Mumbai Using Data Science

## 1. Project Overview

Air pollution is one of the major environmental problems affecting human health and the environment.

This project focuses on analyzing and comparing air quality in two Indian cities, Amaravati and Mumbai, using Data Science and Machine Learning techniques.

The project uses air pollution data to study different pollutants, understand Air Quality Index (AQI) patterns, and predict AQI using a Random Forest Regression model.

An interactive web application is developed using Streamlit to make AQI prediction easier.

## 2. Project Objectives

- To study air quality in Amaravati and Mumbai.
- To analyze different air pollutants.
- To compare AQI levels between the two cities.
- To perform data cleaning and preprocessing.
- To visualize air quality patterns and trends.
- To develop a Machine Learning model for AQI prediction.
- To build an interactive Streamlit application.

## 3. Dataset Description

The project uses air quality data containing information about:

- City
- Date
- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene
- Xylene
- AQI
- AQI Bucket

The dataset contains records for Amaravati and Mumbai.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Joblib | Saving and loading the trained model |

## 5. Project Workflow

1. Dataset collection
2. Data understanding
3. Data cleaning and preprocessing
4. Exploratory Data Analysis (EDA)
5. City-wise AQI comparison
6. Machine Learning model development
7. Model evaluation
8. Streamlit application development
9. AQI prediction and testing

## 6. Exploratory Data Analysis

The project performs analysis using:

- City-wise average AQI comparison
- PM2.5 and PM10 comparison
- AQI category distribution
- Year-wise and month-wise AQI analysis
- Correlation heatmap
- AQI distribution using boxplots

## 7. Machine Learning Model

**Algorithm:** Random Forest Regressor

The model uses city information and pollutant values to predict the Air Quality Index.

**Model evaluation metrics:**

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## 8. Streamlit Application Features

- City selection
- Pollutant value input
- AQI prediction
- AQI category display
- Interactive data science dashboard
- Data visualization
- Model performance evaluation

## 9. AQI Prediction

The application predicts AQI based on the selected city and pollutant values.

The predicted AQI is classified into air quality categories to make the results easier to understand.

## 10. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/Pallavi-2810/Air-quality-analysis-and-pollution-trend-prediction.git
```

### Step 2: Open the project folder

```bash
cd Air-quality-analysis-and-pollution-trend-prediction
```

### Step 3: Install required libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

## 11. Project Outcomes

The project provides an interactive system for analyzing air quality in Amaravati and Mumbai and predicting AQI using Machine Learning.

It helps understand pollution patterns and the relationship between pollutant levels and AQI.

## 12. Author

**Pallavi Bharat Payghan**

TY B.Sc. Data Science

## 13. Project Status

Machine Learning model and Streamlit application developed. Repository documentation and final validation are in progress.

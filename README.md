# Traffic Flow Prediction

## 1. Project Overview

Traffic congestion is a common problem in urban areas. The amount of traffic on a road can change depending on the time of day, day of the week, weather conditions, holidays, and other factors.

The aim of this project is to develop a Machine Learning model that predicts traffic volume based on historical traffic and environmental information.

The project uses the **Metro Interstate Traffic Volume** dataset.

The prediction target is:

`traffic_volume`

which represents the number of vehicles observed during a particular hour.

This project treats Traffic Flow Prediction as a **supervised machine learning regression problem**, because the model predicts a continuous numerical value.

---

## 2. Problem Statement

The objective of this project is:

> To predict the traffic volume for a given time and set of weather conditions using historical traffic data and Machine Learning.

The model receives information such as:

- Holiday information
- Temperature
- Rainfall
- Snowfall
- Cloud coverage
- Main weather condition
- Detailed weather condition
- Date and time

and predicts:

- **Traffic volume**

For example, the model may receive information about traffic conditions at 5:00 PM on a weekday with clear weather and estimate the number of vehicles expected during that hour.

---

## 3. Project Objective

The main objectives of this project are:

1. Obtain and understand a real-world traffic dataset.
2. Clean and preprocess the dataset.
3. Extract useful features from the date and time.
4. Separate input features from the prediction target.
5. Split the data into training and testing sets.
6. Train a Machine Learning regression model.
7. Evaluate the model using appropriate regression metrics.
8. Save the trained Machine Learning pipeline.
9. Use the saved pipeline to make predictions for new traffic conditions.

---

## 4. Dataset

### Dataset Name

**Metro Interstate Traffic Volume**

### Dataset File

`Metro_Interstate_Traffic_Volume.csv`

### Dataset Description

The dataset contains historical traffic volume observations along with weather and time-related information.

The main columns include:

| Column | Description |
|---|---|
| `holiday` | Indicates whether the observation occurred on a holiday |
| `temp` | Temperature |
| `rain_1h` | Amount of rain during the previous hour |
| `snow_1h` | Amount of snow during the previous hour |
| `clouds_all` | Percentage of cloud coverage |
| `weather_main` | Main weather category |
| `weather_description` | Detailed description of the weather |
| `date_time` | Date and time of the observation |
| `traffic_volume` | Number of vehicles observed; this is the target variable |

---

## 5. Target Variable

The target variable is:

`traffic_volume`

The model is trained to predict this value.

For example:

```text
Input:
Time = 17:00
Weather = Clear
Rain = 0
Snow = 0
Cloud coverage = 20%

Output:
Predicted traffic volume = approximately 5000 vehicles

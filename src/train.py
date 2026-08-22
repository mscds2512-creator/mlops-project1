from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT_FOLDER = PROJECT_ROOT / "models"


def prepare_table(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.lower().str.strip()

    frame["date_time"] = pd.to_datetime(frame["date_time"])
    frame = frame.sort_values("date_time")

    timestamp = frame["date_time"]

    frame["hour_of_day"] = timestamp.dt.hour
    frame["weekday_number"] = timestamp.dt.dayofweek
    frame["month_number"] = timestamp.dt.month
    frame["day_number"] = timestamp.dt.day
    frame["is_weekend"] = (frame["weekday_number"] >= 5).astype(int)
    frame["is_rush_hour"] = (
        frame["hour_of_day"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    )

    return frame.drop(columns=["date_time"])


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Cannot find the dataset: {INPUT_FILE}"
        )

    traffic = pd.read_csv(INPUT_FILE)
    traffic = prepare_table(traffic)

    target_name = "traffic_volume"
    X = traffic.drop(columns=target_name)
    y = traffic[target_name]

    category_columns = [
        "holiday",
        "weather_main",
        "weather_description",
    ]

    number_columns = [
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "hour_of_day",
        "weekday_number",
        "month_number",
        "day_number",
        "is_weekend",
        "is_rush_hour",
    ]

    split_point = int(len(X) * 0.8)

    X_train = X.iloc[:split_point]
    X_test = X.iloc[split_point:]
    y_train = y.iloc[:split_point]
    y_test = y.iloc[split_point:]

    numeric_steps = Pipeline(
        [
            ("fill_missing", SimpleImputer(strategy="median")),
        ]
    )

    category_steps = Pipeline(
        [
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformer = ColumnTransformer(
        [
            ("numeric", numeric_steps, number_columns),
            ("category", category_steps, category_columns),
        ]
    )

    estimator = RandomForestRegressor(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=2,
        random_state=17,
        n_jobs=-1,
    )

    traffic_pipeline = Pipeline(
        [
            ("feature_transformer", transformer),
            ("traffic_estimator", estimator),
        ]
    )

    traffic_pipeline.fit(X_train, y_train)
    predicted = traffic_pipeline.predict(X_test)

    results = {
        "model": "RandomForestRegressor",
        "target": target_name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "mean_absolute_error": round(
            float(mean_absolute_error(y_test, predicted)), 2
        ),
        "r2_score": round(float(r2_score(y_test, predicted)), 4),
    }

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    joblib.dump(
        traffic_pipeline,
        OUTPUT_FOLDER / "traffic_volume_pipeline.joblib",
    )

    with open(
        OUTPUT_FOLDER / "evaluation.json",
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(results, output, indent=4)

    print("Traffic model training finished.")
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()
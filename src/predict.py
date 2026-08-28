from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PIPELINE_FILE = ROOT / "models" / "traffic_volume_pipeline.joblib"


def make_row(
    timestamp,
    holiday_name,
    temperature,
    rain_amount,
    snow_amount,
    cloud_percent,
    weather_group,
    weather_detail,
):
    moment = pd.to_datetime(timestamp)

    hour = moment.hour
    weekday = moment.dayofweek

    return pd.DataFrame(
        [
            {
                "holiday": holiday_name,
                "temp": temperature,
                "rain_1h": rain_amount,
                "snow_1h": snow_amount,
                "clouds_all": cloud_percent,
                "weather_main": weather_group,
                "weather_description": weather_detail,
                "hour_of_day": hour,
                "weekday_number": weekday,
                "month_number": moment.month,
                "day_number": moment.day,
                "is_weekend": int(weekday >= 5),
                "is_rush_hour": int(
                    hour in [7, 8, 9, 16, 17, 18]
                ),
            }
        ]
    )


def classify_traffic_level(volume):
    """Bucket a predicted traffic volume into Low / Medium / High."""
    if volume < 2000:
        return "Low"
    elif volume < 4500:
        return "Medium"
    else:
        return "High"


def main():
    if not PIPELINE_FILE.exists():
        raise FileNotFoundError(
            "The trained pipeline does not exist. "
            "Run python src/train.py first."
        )

    pipeline = joblib.load(PIPELINE_FILE)

    sample = make_row(
        timestamp="2018-09-30 17:00:00",
        holiday_name="None",
        temperature=288.5,
        rain_amount=0.0,
        snow_amount=0.0,
        cloud_percent=20,
        weather_group="Clear",
        weather_detail="sky is clear",
    )

    estimate = max(0, float(pipeline.predict(sample)[0]))
    traffic_level = classify_traffic_level(estimate)

    print(
        "Estimated vehicles during the hour:",
        round(estimate),
    )
    print("Traffic Level:", traffic_level)


if __name__ == "__main__":
    main()
import pandas as pd
import joblib

model = joblib.load("models/traffic_model.pkl")
new_data = pd.DataFrame([[5, 2, 1]], columns=["feature1","feature2","feature3"])
prediction = model.predict(new_data)
print("Predicted traffic:", prediction)

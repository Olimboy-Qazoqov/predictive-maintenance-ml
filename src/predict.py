import pickle
import pandas as pd

# Load model
with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Example input
data = pd.DataFrame([{
    "temperature": 70,
    "vibration": 0.8,
    "pressure": 135,
    "machine_age": 4,
    "maintenance": "minor"
}])

prediction = model.predict(data)

print("Failure next 30 days prediction:", prediction[0])
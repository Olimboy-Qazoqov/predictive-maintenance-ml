import pickle
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from pipeline import create_pipeline

# Load data
df = pd.read_csv("../data/machine_data.csv")

X = df.drop("failure_next_30d", axis=1)
y = df["failure_next_30d"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline
model = create_pipeline()

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("F1 Score:", f1)

# Save model
with open("../models/model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save metrics
metrics = {"accuracy": accuracy, "f1_score": f1}
with open("../models/metrics.json", "w") as f:
    json.dump(metrics, f)

print("Model and metrics saved!")
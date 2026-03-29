# Predictive Maintenance using Machine Learning

## Project Overview
This project is an end-to-end machine learning solution for predicting whether an industrial machine is likely to fail within the next 30 days.

It simulates a real-world **predictive maintenance system** using sensor data and machine information.

---

## Dataset
The dataset contains simulated industrial data with the following features:

| Feature        | Type        | Description                          |
|----------------|------------|--------------------------------------|
| temperature    | numerical  | Machine temperature (°C)             |
| vibration      | numerical  | Vibration level                      |
| pressure       | numerical  | Pressure reading                     |
| machine_age    | numerical  | Machine age (years)                  |
| maintenance    | categorical| Type of last maintenance             |
| failure_next_30d | target   | 0 = No failure, 1 = Failure expected |

---

## Project Structure


predictive-maintenance/
│
├── data/ # Dataset
├── models/ # Saved model and metrics
│ ├── model.pkl
│ └── metrics.json
├── src/ # Source code
│ ├── train.py
│ ├── predict.py
│ └── pipeline.py
├── notebooks/ # (Planned) Data exploration
├── requirements.txt
└── README.md


---

## Technologies Used

- Python  
- pandas  
- NumPy  
- scikit-learn  

---

## Machine Learning Approach

- Data preprocessing using **ColumnTransformer**
- Feature scaling with **StandardScaler**
- Encoding categorical variables using **OneHotEncoder**
- Model: **Random Forest Classifier**
- Pipeline used to ensure consistent preprocessing and prediction

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- F1 Score

Metrics are saved in:

models/metrics.json


---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
2. Train the model
python src/train.py

This will:

Train the model
Save it to models/model.pkl
Save metrics to models/metrics.json
3. Run prediction
python src/predict.py
Example Input
{
  "temperature": 70,
  "vibration": 0.8,
  "pressure": 135,
  "machine_age": 4,
  "maintenance": "minor"
}
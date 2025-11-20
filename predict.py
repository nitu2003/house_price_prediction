import pandas as pd
import joblib

# Load the saved model
model = joblib.load("house_price_lr.pkl")

# Sample input (match your Boston dataset columns)
sample = pd.DataFrame([{
    "CRIM": 0.1,
    "ZN": 0,
    "INDUS": 8.14,
    "CHAS": 0,
    "NOX": 0.538,
    "RM": 6.0,
    "AGE": 65,
    "DIS": 4.09,
    "RAD": 4,
    "TAX": 307,
    "PTRATIO": 21,
    "B": 390,
    "LSTAT": 12.5
}])

# Prediction
prediction = model.predict(sample)
print("Predicted House Price (MEDV):", prediction[0])

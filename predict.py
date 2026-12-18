import joblib
import pandas as pd

# ==========================
# Load Trained Model
# ==========================
model = joblib.load("models/fraud_model.pkl")

print("=" * 50)
print("AI Fraud Detection System")
print("=" * 50)

print("\nEnter transaction details:\n")

# Take user input
time = float(input("Time: "))
amount = float(input("Amount: "))

# V1 to V28 features
features = [time]

for i in range(1, 29):
    value = float(input(f"V{i}: "))
    features.append(value)

features.append(amount)

# Create DataFrame
columns = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8", "V9", "V10", "V11", "V12", "V13", "V14",
    "V15", "V16", "V17", "V18", "V19", "V20", "V21",
    "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]

input_data = pd.DataFrame([features], columns=columns)

# Predict
prediction = model.predict(input_data)[0]

print("\n" + "=" * 50)

if prediction == 1:
    print("⚠️ Fraudulent Transaction Detected!")
else:
    print("✅ Legitimate Transaction")

print("=" * 50)
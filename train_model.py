import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.preprocess import preprocess_data

# ==========================================
# Load Dataset
# ==========================================
print("Loading dataset...")

data = pd.read_csv("archive/creditcard.csv")

print("Dataset loaded successfully!")
print("Original Shape:", data.shape)

# ==========================================
# Preprocess Dataset
# ==========================================
data = preprocess_data(data)

print("After Preprocessing:", data.shape)

# ==========================================
# Sample 50,000 rows for faster training
# ==========================================
data = data.sample(n=50000, random_state=42)

print("Training Shape:", data.shape)

# ==========================================
# Features and Target
# ==========================================
X = data.drop("Class", axis=1)
y = data["Class"]

# ==========================================
# Split Dataset
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# Create Model
# ==========================================
print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=20,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training Completed!")

# ==========================================
# Prediction
# ==========================================
y_pred = model.predict(X_test)

# ==========================================
# Accuracy
# ==========================================
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")
print(f"Accuracy: {accuracy*100:.2f}%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ==========================================
# Save Model
# ==========================================
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fraud_model.pkl")

print("\nModel saved successfully!")
print("Saved to: models/fraud_model.pkl")
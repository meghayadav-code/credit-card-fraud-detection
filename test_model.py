
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset and saved model
df = pd.read_csv("data/creditcard.csv")
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Use a sample of actual transactions
sample = df.sample(n=5000, random_state=42)

X = sample.drop("Class", axis=1)
y = sample["Class"]

# Apply the same saved scaler
X_scaled = scaler.transform(X)

# Predict
predictions = model.predict(X_scaled)

print("Actual transactions tested:", len(sample))
print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification Report:")
print(classification_report(y, predictions, zero_division=0))

import json
from sklearn.metrics import precision_score, recall_score, f1_score

results = {
    "precision": float(precision_score(y, predictions, zero_division=0)),
    "recall": float(recall_score(y, predictions, zero_division=0)),
    "f1_score": float(f1_score(y, predictions, zero_division=0)),
    "confusion_matrix": confusion_matrix(y, predictions).tolist()
}

with open("model_metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("Model evaluation results saved!")

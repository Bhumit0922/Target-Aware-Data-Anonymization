# load_models.py
import joblib
import pandas as pd

# Load all trained models
try:
    raw_model = joblib.load("heart_model_for_raw.pkl")
    anon_model = joblib.load("heart_model_for_anon.pkl")
    tada_model = joblib.load("heart_model_for_tada.pkl")
    print("✅ All models loaded successfully!\n")
except Exception as e:
    print("❌ Error loading models:", e)
    exit()

# Example input for testing (replace with your dataset)
df = pd.read_csv("heart_disease.csv")
X_sample = df.drop("target", axis=1).head(5)

# Predict using each model
print("Raw Model Predictions:", raw_model.predict(X_sample))
print("Anon Model Predictions:", anon_model.predict(X_sample))
print("TADA Model Predictions:", tada_model.predict(X_sample))

# train_all_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import re
import os


# ---------- Function: Clean ranges ----------
def convert_range_to_mean(value):
    """Convert '[a-b]' or '[a.b-c.d]' to mean value."""
    if pd.isna(value) or value == "":
        return np.nan
    match = re.match(r"\[([\d\.]+)-([\d\.]+)\]", str(value))
    if match:
        low, high = map(float, match.groups())
        return (low + high) / 2
    else:
        try:
            return float(value)
        except:
            return value


# ---------- Function: Train model on one dataset ----------
def train_on_dataset(file_path, dataset_name):
    if not os.path.exists(file_path):
        print(f"⚠️ Skipping {dataset_name}: File not found → {file_path}")
        return None, None

    df = pd.read_csv(file_path)

    # Clean ranges
    for col in df.columns:
        df[col] = df[col].apply(convert_range_to_mean)

    # Fill missing numeric values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    if "target" not in df.columns:
        print(f"⚠️ {dataset_name}: No 'target' column found. Skipping...")
        return None, None

    X = df.drop("target", axis=1)
    y = df["target"]

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Train
    model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print(f"\n=== {dataset_name.upper()} Dataset ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Macro: {f1_macro:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Save model
    model_filename = f"heart_model_for_{dataset_name.lower()}.pkl"
    joblib.dump(model, model_filename)
    print(f"✅ Saved model: {model_filename}")

    return acc, f1_macro


# ---------- Train models on all datasets ----------
datasets = {
    "raw": "raw_output.csv",
    "anon": "anon_output.csv",
    "tada": "tada_output.csv",
}

results = {}

for name, path in datasets.items():
    acc, f1 = train_on_dataset(path, name)
    if acc is not None:
        results[name] = {"Accuracy": acc, "F1-Macro": f1}

# ---------- Print summary ----------
if results:
    print("\n=== Final Comparison ===")
    summary_df = pd.DataFrame(results).T
    print(summary_df)
    summary_df.to_csv("model_performance_summary.csv")
    print("\n📊 Summary saved as 'model_performance_summary.csv'")

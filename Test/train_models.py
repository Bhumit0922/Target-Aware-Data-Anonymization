# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def parse_range(value):
    """Convert [a-b] to mean value (used for anonymized datasets)."""
    if isinstance(value, str) and value.startswith('[') and value.endswith(']'):
        a, b = map(float, value[1:-1].split('-'))
        return (a + b) / 2
    try:
        return float(value)
    except:
        return np.nan

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    # ✅ Replace applymap() with apply(pd.Series.map)
    for col in df.columns:
        df[col] = df[col].map(parse_range)
    df = df.dropna()
    X = df.drop('target', axis=1)
    y = df['target']
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.3, random_state=42)

def train_and_evaluate(file_path, dataset_name):
    X_train, X_test, y_train, y_test = preprocess_data(file_path)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{dataset_name} Dataset Accuracy: {acc * 100:.2f}%")
    return acc

# Run models
raw_acc = train_and_evaluate("raw_output.csv", "Raw")
anon_acc = train_and_evaluate("anon_output.csv", "Anon")
tada_acc = train_and_evaluate("tada_output.csv", "TADA")

print("\n--- Summary ---")
print(f"Raw Accuracy:  {raw_acc*100:.2f}%")
print(f"Anon Accuracy: {anon_acc*100:.2f}%")
print(f"TADA Accuracy: {tada_acc*100:.2f}%")

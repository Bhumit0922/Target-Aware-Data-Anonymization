# ------------------------------------------------------------
# File: phase5_k_variation_analysis.py
# Purpose: Plot Accuracy and F1 vs k (constant l) for RAW, ANON, and TA-DA datasets
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import os

# --- Step 1: Paths ---
datasets = {
    "RAW": "bank_encoded.csv",
    "ANON": "bank_k_anon.csv",
    "TA-DA": "bank_anonymized.csv",
}

# --- Step 2: Define Parameters ---
k_values = [5, 10, 15, 20, 25, 30]
l_value = 3  # constant l for analysis


# --- Step 3: Define Evaluation Function ---
def evaluate(df):
    X = df.drop(columns=["y"])
    y = df["y"]
    X = pd.get_dummies(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=5)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return accuracy_score(y_test, preds), f1_score(y_test, preds, average="macro")


# --- Step 4: Run Evaluation Across k Values ---
results = {
    "k": [],
    "RAW_Acc": [],
    "RAW_F1": [],
    "ANON_Acc": [],
    "ANON_F1": [],
    "TA-DA_Acc": [],
    "TA-DA_F1": [],
}

for k in k_values:
    print(f"🔍 Evaluating datasets for k={k} (l={l_value})...")
    row = {"k": k}

    for name, path in datasets.items():
        if not os.path.exists(path):
            print(f"⚠️ {path} not found, skipping {name}")
            row[f"{name}_Acc"] = np.nan
            row[f"{name}_F1"] = np.nan
            continue

        df = pd.read_csv(path)
        acc, f1 = evaluate(df)
        row[f"{name}_Acc"] = acc
        row[f"{name}_F1"] = f1

    for key, val in row.items():
        if key not in results:
            results[key] = []
        results[key].append(val)

# --- Step 5: Convert to DataFrame ---
results_df = pd.DataFrame(results)
results_df.to_csv("phase5_k_variation_metrics.csv", index=False)
print("\n✅ Results saved to phase5_k_variation_metrics.csv")
print(results_df)

# --- Step 6: Plot Accuracy vs k ---
plt.figure(figsize=(8, 5))
plt.plot(results_df["k"], results_df["RAW_Acc"], marker="o", label="RAW")
plt.plot(results_df["k"], results_df["ANON_Acc"], marker="s", label="ANON")
plt.plot(results_df["k"], results_df["TA-DA_Acc"], marker="^", label="TA-DA")
plt.title(f"Accuracy vs k (l={l_value}) - Bank Dataset")
plt.xlabel("k value")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("phase5_accuracy_vs_k.png", dpi=300)
plt.show()

# --- Step 7: Plot F1 vs k ---
plt.figure(figsize=(8, 5))
plt.plot(results_df["k"], results_df["RAW_F1"], marker="o", label="RAW")
plt.plot(results_df["k"], results_df["ANON_F1"], marker="s", label="ANON")
plt.plot(results_df["k"], results_df["TA-DA_F1"], marker="^", label="TA-DA")
plt.title(f"F1-macro vs k (l={l_value}) - Bank Dataset")
plt.xlabel("k value")
plt.ylabel("F1-macro")
plt.legend()
plt.grid(True)
plt.savefig("phase5_f1_vs_k.png", dpi=300)
plt.show()

print("✅ Graphs saved: phase5_accuracy_vs_k.png and phase5_f1_vs_k.png")

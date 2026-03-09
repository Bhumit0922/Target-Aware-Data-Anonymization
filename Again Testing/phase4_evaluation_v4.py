# ------------------------------------------------------------
# File: phase4_evaluation_v4.py
# Purpose: Evaluate Raw, Anon, and TA-DA datasets for each (k, l)
# Input : bank_encoded.csv, bank_k_anon_k{k}_l{l}.csv, bank_anonymized_k{k}_l{l}.csv
# Output: phase4_metrics_all.csv + accuracy/f1 graphs
# ------------------------------------------------------------

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

# ---------- Parameters ----------
k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

RAW_FILE = "bank_encoded.csv"
ANON_FILE = f"bank_k_anon_k{k}_l{l}.csv"
TADA_FILE = f"bank_anonymized_k{k}_l{l}.csv"
METRICS_FILE = "phase4_metrics_all.csv"

LABEL_COL = "y"
SENSITIVE_COL = "default"


# ============================================================
# Utility: load dataset safely
# ============================================================
def load_dataset(path):
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        return None
    df = pd.read_csv(path)
    print(f"✅ Loaded {os.path.basename(path)} ({df.shape[0]} rows)")
    return df


# ============================================================
# Utility: expand generalized dataset for classification
# ============================================================
def expand_generalized_dataset(df, samples_per_group=3):
    """
    Expand generalized datasets (ANON / TA-DA) into synthetic records.
    For each group row like '{a,b}', '[1-5]', generate a few random samples.
    """
    expanded_rows = []

    for _, row in df.iterrows():
        reps = int(row.get("records_represented", samples_per_group))
        reps = min(reps, samples_per_group)
        base = {}
        for col, val in row.items():
            if isinstance(val, str):
                # interval [x-y]
                if val.startswith("[") and val.endswith("]"):
                    try:
                        a, b = val[1:-1].split("-")
                        a, b = float(a), float(b)
                        base[col] = np.random.uniform(a, b)
                    except:
                        base[col] = np.nan
                # categorical {a,b,c}
                elif val.startswith("{") and val.endswith("}"):
                    items = [v.strip() for v in val[1:-1].split(",")]
                    base[col] = np.random.choice(items)
                else:
                    base[col] = val
            else:
                base[col] = val
        for _ in range(reps):
            expanded_rows.append(base.copy())

    expanded_df = pd.DataFrame(expanded_rows)
    print(f"Expanded generalized dataset → {expanded_df.shape}")
    return expanded_df


# ============================================================
# Evaluate a dataset with LabelEncoder instead of one-hot
# ============================================================
def evaluate_dataset(df, label_col=LABEL_COL):
    if label_col not in df.columns:
        print(f"⚠️ Missing label column {label_col} in dataset")
        return np.nan, np.nan

    X = df.drop(columns=[label_col], errors="ignore").copy()
    y = df[label_col].replace({"yes": 1, "no": 0, "1": 1, "0": 0}).astype(int)

    # Label encode categorical features
    for col in X.columns:
        if X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred), 4)
    f1 = round(f1_score(y_test, y_pred, average="macro"), 4)
    return acc, f1


# ============================================================
# Main evaluation logic
# ============================================================
print(f"\n🚀 Evaluating for k={k}, l={l} ...")

raw_df = load_dataset(RAW_FILE)
anon_df = load_dataset(ANON_FILE)
tada_df = load_dataset(TADA_FILE)

raw_acc, raw_f1 = evaluate_dataset(raw_df)
print(f"RAW: Acc={raw_acc}, F1={raw_f1}")

anon_exp = expand_generalized_dataset(anon_df)
anon_acc, anon_f1 = evaluate_dataset(anon_exp)
print(f"ANON: Acc={anon_acc}, F1={anon_f1}")

tada_exp = expand_generalized_dataset(tada_df)
tada_acc, tada_f1 = evaluate_dataset(tada_exp)
print(f"TA-DA: Acc={tada_acc}, F1={tada_f1}")

# ============================================================
# Append metrics to CSV
# ============================================================
row = {
    "k": k,
    "l": l,
    "RAW_Acc": raw_acc,
    "RAW_F1": raw_f1,
    "ANON_Acc": anon_acc,
    "ANON_F1": anon_f1,
    "TADA_Acc": tada_acc,
    "TADA_F1": tada_f1,
}

if os.path.exists(METRICS_FILE):
    df_metrics = pd.read_csv(METRICS_FILE)
    df_metrics = pd.concat([df_metrics, pd.DataFrame([row])], ignore_index=True)
else:
    df_metrics = pd.DataFrame([row])

df_metrics.to_csv(METRICS_FILE, index=False)
print(f"✅ Saved metrics to {METRICS_FILE}")

# ============================================================
# Plot Accuracy & F1 vs k (fixed l)
# ============================================================
df_plot = df_metrics[df_metrics["l"] == l]

plt.figure(figsize=(8, 5))
plt.plot(df_plot["k"], df_plot["RAW_Acc"], marker="o", label="RAW")
plt.plot(df_plot["k"], df_plot["ANON_Acc"], marker="o", label="ANON")
plt.plot(df_plot["k"], df_plot["TADA_Acc"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("Accuracy")
plt.title(f"Accuracy vs k (l={l} fixed)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_vs_k_fixed_l2.png")
print("✅ Saved: accuracy_vs_k_fixed_l2.png")

plt.figure(figsize=(8, 5))
plt.plot(df_plot["k"], df_plot["RAW_F1"], marker="o", label="RAW")
plt.plot(df_plot["k"], df_plot["ANON_F1"], marker="o", label="ANON")
plt.plot(df_plot["k"], df_plot["TADA_F1"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("F1 Macro")
plt.title(f"F1 Macro vs k (l={l} fixed)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("f1_vs_k_fixed_l2.png")
print("✅ Saved: f1_vs_k_fixed_l2.png")
print("------------------------------------------------------------")

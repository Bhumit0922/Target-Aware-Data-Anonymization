# This file is for new k and l pair check does we get result accorading to paper or not


# ------------------------------------------------------------
# File: phase4_evaluation_v3.py
# Purpose: Fair evaluation for Raw, Classical, and TA-DA datasets
#          for each (k, l) combination.
# Fixes inflated accuracy by expanding group-level anonymized data
#          back to per-record length.
# Input:
#   - bank_encoded.csv (RAW)
#   - bank_k_anon_k{k}_l{l}.csv
#   - bank_anonymized_k{k}_l{l}.csv
#   - bank_group_assignment_k{k}_l{l}.csv
# Output:
#   - phase4_metrics_all.csv (appended)
#   - accuracy_vs_k_fixed_l{l}.png
#   - f1_vs_k_fixed_l{l}.png
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import os, sys
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1️⃣ Read parameters
# ------------------------------------------------------------
k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

print(f"\n🚀 Evaluating for k={k}, l={l} ...")

RAW_FILE = "bank_encoded.csv"
ANON_FILE = f"bank_k_anon_k{k}_l{l}.csv"
TADA_FILE = f"bank_anonymized_k{k}_l{l}.csv"
GROUP_FILE = f"bank_group_assignment_k{k}_l{l}.csv"
OUT_CSV = "phase4_metrics_all.csv"


# ------------------------------------------------------------
# 2️⃣ Utility: expand group-level file to match original record count
# ------------------------------------------------------------
def expand_group_data(clean_df, anon_df, group_file):
    """Return anonymized DataFrame expanded to original record count."""
    if not os.path.exists(group_file):
        raise FileNotFoundError(group_file)
    groups = pd.read_csv(group_file)
    if "group_id" not in groups.columns:
        raise ValueError("Group file missing 'group_id' column")

    # ensure same order
    clean_df = clean_df.copy()
    clean_df["group_id"] = groups["group_id"]

    expanded = []
    for gid in clean_df["group_id"].unique():
        # get corresponding generalized record
        gen = anon_df[anon_df["group_id"] == gid]
        if gen.empty:
            # fallback if group missing
            continue
        gen_row = gen.iloc[0].to_dict()
        count = len(clean_df[clean_df["group_id"] == gid])
        expanded.extend([gen_row] * count)
    expanded_df = pd.DataFrame(expanded)
    return expanded_df.reset_index(drop=True)


# ------------------------------------------------------------
# 3️⃣ Utility: model evaluation
# ------------------------------------------------------------
def evaluate_dataset(df, label_col="y"):
    """Train/test Decision Tree on dataset."""
    if label_col not in df.columns:
        raise ValueError(f"Missing {label_col} column")

    # convert categorical to dummies
    X = pd.get_dummies(df.drop(columns=[label_col]), drop_first=True)
    y = df[label_col].replace({"yes": 1, "no": 0}).astype(int)

    # remove rows where y cannot be cast to int
    y = y[y.isin([0, 1])]
    X = X.loc[y.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(random_state=42, criterion="entropy")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = round(accuracy_score(y_test, preds), 5)
    f1 = round(f1_score(y_test, preds, average="macro"), 5)
    return acc, f1


# ------------------------------------------------------------
# 4️⃣ Evaluate all three datasets
# ------------------------------------------------------------
raw_df = pd.read_csv(RAW_FILE)
clean_df = pd.read_csv("bank_preprocessed.csv")

# --- RAW ---
raw_acc, raw_f1 = evaluate_dataset(raw_df)
print(f"RAW: Acc={raw_acc}, F1={raw_f1}")

# --- ANON ---
anon_df = pd.read_csv(ANON_FILE)
anon_df_expanded = expand_group_data(clean_df, anon_df, GROUP_FILE)
anon_acc, anon_f1 = evaluate_dataset(anon_df_expanded)
print(f"ANON: Acc={anon_acc}, F1={anon_f1}")

# --- TA-DA ---
tada_df = pd.read_csv(TADA_FILE)
tada_df_expanded = expand_group_data(clean_df, tada_df, GROUP_FILE)
tada_acc, tada_f1 = evaluate_dataset(tada_df_expanded)
print(f"TA-DA: Acc={tada_acc}, F1={tada_f1}")

# ------------------------------------------------------------
# 5️⃣ Append results to CSV
# ------------------------------------------------------------
result_row = {
    "k": k,
    "l": l,
    "RAW_Acc": raw_acc,
    "RAW_F1": raw_f1,
    "ANON_Acc": anon_acc,
    "ANON_F1": anon_f1,
    "TADA_Acc": tada_acc,
    "TADA_F1": tada_f1,
}

if os.path.exists(OUT_CSV):
    df_all = pd.read_csv(OUT_CSV)
    df_all = pd.concat([df_all, pd.DataFrame([result_row])], ignore_index=True)
else:
    df_all = pd.DataFrame([result_row])

df_all.to_csv(OUT_CSV, index=False)
print(f"✅ Saved metrics to {OUT_CSV}")

# ------------------------------------------------------------
# 6️⃣ Plot Acc and F1 vs k (for same l)
# ------------------------------------------------------------
same_l = df_all[df_all["l"] == l]

plt.figure(figsize=(7, 5))
plt.plot(same_l["k"], same_l["RAW_Acc"], marker="o", label="RAW")
plt.plot(same_l["k"], same_l["TADA_Acc"], marker="o", label="TA-DA")
plt.plot(same_l["k"], same_l["ANON_Acc"], marker="o", label="Classical Anon")
plt.title(f"Accuracy vs k (l={l})")
plt.xlabel("k value")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"accuracy_vs_k_fixed_l{l}.png")
plt.close()

plt.figure(figsize=(7, 5))
plt.plot(same_l["k"], same_l["RAW_F1"], marker="o", label="RAW")
plt.plot(same_l["k"], same_l["TADA_F1"], marker="o", label="TA-DA")
plt.plot(same_l["k"], same_l["ANON_F1"], marker="o", label="Classical Anon")
plt.title(f"F1 vs k (l={l})")
plt.xlabel("k value")
plt.ylabel("F1-score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"f1_vs_k_fixed_l{l}.png")
plt.close()

print(f"✅ Graphs saved: accuracy_vs_k_fixed_l{l}.png & f1_vs_k_fixed_l{l}.png")
print("------------------------------------------------------------")

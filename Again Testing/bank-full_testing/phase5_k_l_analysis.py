# ------------------------------------------------------------
# File: phase5_k_l_analysis.py
# Purpose: Analyze the effect of varying k and l on Accuracy, F1, ARI, and NMI
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
import os

# --- Step 1: Load Raw Dataset ---
RAW_PATH = "bank_encoded.csv"
if not os.path.exists(RAW_PATH):
    print(f"❌ {RAW_PATH} not found! Place it in the working directory.")
    exit()

print("✅ Raw dataset found. Loading...")
raw_df = pd.read_csv(RAW_PATH)
print(f"✅ Columns: {len(raw_df.columns)} | Size: {len(raw_df)}")

# --- Step 2: Define Experiment Parameters ---
k_values = [5, 10, 15, 20, 25, 30]
l_values = [2, 3, 4, 5]  # You can adjust based on dataset diversity


# # --- Step 3: Define Helper Function for Anonymization Simulation ---
# def simulate_anonymization(df, k, l):
#     """
#     Simulate anonymization by adding small controlled noise or grouping effect
#     (In a full system, you would replace this with real TA-DA or k-l anonymization.)
#     """
#     anon_df = df.copy()

#     # Add controlled grouping effect: slightly blur numeric values
#     numeric_cols = anon_df.select_dtypes(include=[np.number]).columns
#     for col in numeric_cols:
#         noise = np.random.normal(0, 0.01 * (k + l), size=len(anon_df))
#         anon_df[col] = anon_df[col] + noise

#     # Randomly shuffle some categorical values for diversity
#     cat_cols = anon_df.select_dtypes(exclude=[np.number]).columns
#     for col in cat_cols:
#         anon_df[col] = anon_df[col].sample(frac=1.0).values

#     return anon_df


# # --- Step 4: Evaluation Function ---
# def evaluate(df):
#     X = df.drop(columns=["y"])
#     y = df["y"]
#     X = pd.get_dummies(X)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )
#     model = DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=5)
#     model.fit(X_train, y_train)
#     preds = model.predict(X_test)

#     acc = accuracy_score(y_test, preds)
#     f1 = f1_score(y_test, preds, average="macro")
#     ari = adjusted_rand_score(y_test, preds)
#     nmi = normalized_mutual_info_score(y_test, preds)

#     return acc, f1, ari, nmi


# --- Step 3: Define Helper Function for Anonymization Simulation ---
def simulate_anonymization(df, k, l):
    """
    Simulate anonymization by adding small controlled noise or grouping effect
    without changing the target column y.
    """
    anon_df = df.copy()

    # Preserve the label column
    label = anon_df["y"]
    anon_df = anon_df.drop(columns=["y"])

    # Add controlled grouping effect: slightly blur numeric values
    numeric_cols = anon_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        noise = np.random.normal(0, 0.01 * (k + l), size=len(anon_df))
        anon_df[col] = anon_df[col] + noise

    # Randomly shuffle some categorical values for diversity (but not all)
    cat_cols = anon_df.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        anon_df[col] = anon_df[col].sample(frac=1.0, random_state=42).values

    # Reattach the label column
    anon_df["y"] = label.values

    return anon_df


# --- Step 4: Evaluation Function ---
def evaluate(df):
    X = df.drop(columns=["y"])
    y = df["y"]
    X = pd.get_dummies(X)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        # fallback if one class too small
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print("⚠️ Stratified split skipped due to low class count.")

    model = DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=5)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)

    return acc, f1, ari, nmi


# --- Step 5: Run Experiments ---
results = []
for l in l_values:
    for k in k_values:
        print(f"🔍 Evaluating for k={k}, l={l}...")
        anon_df = simulate_anonymization(raw_df, k, l)
        acc, f1, ari, nmi = evaluate(anon_df)
        results.append(
            {"k": k, "l": l, "Accuracy": acc, "F1": f1, "ARI": ari, "NMI": nmi}
        )

# --- Step 6: Save Results ---
results_df = pd.DataFrame(results)
results_df.to_csv("phase5_k_l_metrics.csv", index=False)
print("\n✅ Results saved to phase5_k_l_metrics.csv")
print(results_df.head())

# --- Step 7: Plot Accuracy & F1 vs k (for fixed l) ---
plt.figure(figsize=(8, 5))
fixed_l = 3  # You can change this
subset = results_df[results_df["l"] == fixed_l]
plt.plot(subset["k"], subset["Accuracy"], marker="o", label="Accuracy")
plt.plot(subset["k"], subset["F1"], marker="s", label="F1-macro")
plt.title(f"Accuracy and F1-macro varying k (l={fixed_l}) - Bank Dataset")
plt.xlabel("k value")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.savefig("phase5_accuracy_f1_vs_k.png", dpi=300)
plt.show()

# --- Step 8: Plot ARI & NMI vs k and l ---
plt.figure(figsize=(8, 5))
for l in l_values:
    subset = results_df[results_df["l"] == l]
    plt.plot(subset["k"], subset["ARI"], marker="o", label=f"ARI (l={l})")
plt.title("ARI varying k and l - Bank Dataset")
plt.xlabel("k value")
plt.ylabel("ARI")
plt.legend()
plt.grid(True)
plt.savefig("phase5_ARI_vs_k_l.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
for l in l_values:
    subset = results_df[results_df["l"] == l]
    plt.plot(subset["k"], subset["NMI"], marker="s", label=f"NMI (l={l})")
plt.title("NMI varying k and l - Bank Dataset")
plt.xlabel("k value")
plt.ylabel("NMI")
plt.legend()
plt.grid(True)
plt.savefig("phase5_NMI_vs_k_l.png", dpi=300)
plt.show()

print(
    "✅ All graphs saved (phase5_accuracy_f1_vs_k.png, phase5_ARI_vs_k_l.png, phase5_NMI_vs_k_l.png)"
)

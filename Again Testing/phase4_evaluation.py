# # ------------------------------------------------------------
# # File: phase4_evaluation.py
# # Purpose: Evaluate and compare Raw, Anon, and TA-DA datasets
# # Input: bank_encoded.csv, bank_anonymized.csv, (optional bank_k_anon.csv)
# # Output: phase4_metrics.csv and printed results
# # ------------------------------------------------------------

# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# import os

# # --- Step 1: File paths ---
# raw_path = r"bank_encoded.csv"  # Raw data
# tada_path = r"bank_anonymized.csv"  # TA-DA data
# anon_path = r"bank_k_anon.csv"  # Optional classical anonymization

# # --- Step 2: Load datasets ---
# print("🔍 Checking datasets...")

# if not os.path.exists(raw_path):
#     print("❌ Raw dataset not found! Please check the path.")
#     exit()
# if not os.path.exists(tada_path):
#     print("❌ TA-DA anonymized dataset not found! Please run Phase 3 first.")
#     exit()

# print("✅ Raw and TA-DA datasets found.")
# if os.path.exists(anon_path):
#     print("✅ Classical anonymization dataset found.")
# else:
#     print("⚠️ bank_k_anon.csv not found. Comparison will only include Raw and TA-DA.")
#     anon_path = None


# # --- Step 3: Define evaluation function ---
# def evaluate_dataset(df, label_col="y"):
#     """Train and evaluate a Decision Tree classifier."""
#     if label_col not in df.columns:
#         print(f"❌ Label column '{label_col}' missing in dataset.")
#         return None

#     X = df.drop(columns=[label_col])
#     y = df[label_col]

#     # Encode categorical columns if needed
#     X = pd.get_dummies(X)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )

#     model = DecisionTreeClassifier(random_state=42)
#     model.fit(X_train, y_train)
#     preds = model.predict(X_test)

#     return {
#         "Accuracy": round(accuracy_score(y_test, preds), 4),
#         "Precision": round(precision_score(y_test, preds, average="macro"), 4),
#         "Recall": round(recall_score(y_test, preds, average="macro"), 4),
#         "F1": round(f1_score(y_test, preds, average="macro"), 4),
#     }


# # --- Step 4: Evaluate datasets ---
# results = {}

# print("\n📊 Evaluating RAW dataset...")
# raw_df = pd.read_csv(raw_path)
# results["RAW"] = evaluate_dataset(raw_df)

# if anon_path:
#     print("\n📊 Evaluating CLASSICAL ANONYMIZATION dataset...")
#     anon_df = pd.read_csv(anon_path)
#     results["ANON"] = evaluate_dataset(anon_df)

# print("\n📊 Evaluating TA-DA dataset...")
# tada_df = pd.read_csv(tada_path)
# results["TA-DA"] = evaluate_dataset(tada_df)

# # --- Step 5: Display results ---
# print("\n==============================")
# print("📈 COMPARISON RESULTS (Phase 4)")
# print("==============================\n")
# for name, metrics in results.items():
#     print(f"--- {name} ---")
#     for k, v in metrics.items():
#         print(f"{k}: {v}")
#     print()

# # --- Step 6: Save results ---
# metrics_df = pd.DataFrame(results).T
# metrics_df.to_csv("phase4_metrics.csv", index=True)

# print("✅ Metrics saved to:", os.path.abspath("phase4_metrics.csv"))
# print("\nFinal Comparison Table:\n", metrics_df)


# new code start here
# ------------------------------------------------------------
# File: phase4_evaluation.py
# Purpose: Evaluate datasets for dynamic (k, l)
# Output: phase4_metrics_all.csv
# ------------------------------------------------------------

import pandas as pd, os, sys
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

raw = "bank_encoded.csv"
anon = f"bank_k_anon_k{k}_l{l}.csv"
tada = f"bank_anonymized_k{k}_l{l}.csv"


def evaluate(df):
    y = df["y"]
    X = df.drop(columns=["y"])
    X = pd.get_dummies(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")


raw_df = pd.read_csv(raw)
anon_df = pd.read_csv(anon)
tada_df = pd.read_csv(tada)

results = {
    "k": k,
    "l": l,
    "RAW_Acc": evaluate(raw_df)[0],
    "RAW_F1": evaluate(raw_df)[1],
    "ANON_Acc": evaluate(anon_df)[0],
    "ANON_F1": evaluate(anon_df)[1],
    "TADA_Acc": evaluate(tada_df)[0],
    "TADA_F1": evaluate(tada_df)[1],
}

out = "phase4_metrics_all.csv"
pd.DataFrame([results]).to_csv(
    out, mode="a", header=not os.path.exists(out), index=False
)
print(f"✅ Metrics appended for k={k}, l={l} → {out}")

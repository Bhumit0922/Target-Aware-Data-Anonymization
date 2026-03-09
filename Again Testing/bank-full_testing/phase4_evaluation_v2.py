# ------------------------------------------------------------
# File: phase4_evaluation_v2.py
# Purpose: Compare Decision Tree and Random Forest models on Raw, Anon, and TA-DA datasets
# ------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

# --- Step 1: Paths ---
datasets = {
    "RAW": "bank_encoded.csv",
    "ANON": "bank_k_anon.csv",
    "TA-DA": "bank_anonymized.csv",
}


# --- Step 2: Define Evaluation Function ---
# def evaluate(df, label_col="y", model_type="DT"):
#     X = df.drop(columns=[label_col])
#     y = df[label_col]
#     X = pd.get_dummies(X)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     if model_type == "DT":
#         model = DecisionTreeClassifier(
#             random_state=42, max_depth=10, min_samples_leaf=5
#         )
#     else:
#         model = RandomForestClassifier(
#             n_estimators=100,
#             random_state=42,
#             class_weight="balanced",
#             max_depth=10,
#             min_samples_leaf=5,
#         )

#     model.fit(X_train, y_train)
#     preds = model.predict(X_test)

#     return {
#         "Accuracy": round(accuracy_score(y_test, preds), 4),
#         "Precision": round(precision_score(y_test, preds, average="macro"), 4),
#         "Recall": round(recall_score(y_test, preds, average="macro"), 4),
#         "F1": round(f1_score(y_test, preds, average="macro"), 4),
#     }


def evaluate(df, label_col="y", model_type="DT"):
    # Prepare features and label
    X = df.drop(columns=[label_col])
    y = df[label_col].astype(str).str.replace("{", "").str.replace("}", "").str.strip()

    # Handle mixed labels like "0, 1"
    def parse_label(val):
        vals = [v.strip() for v in val.split(",") if v.strip() != ""]
        vals = list(map(int, vals))
        return 1 if len(set(vals)) > 1 else vals[0]  # if both 0 & 1 exist, assign 1

    y = y.apply(parse_label)

    # Encode categorical features
    X = pd.get_dummies(X)

    # Check if there are at least 2 classes
    unique_classes = y.nunique()
    if unique_classes < 2:
        print("⚠️ Only one class found in labels. Using random split without stratify.")
        stratify_param = None
    else:
        stratify_param = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_param
    )

    # Choose model
    if model_type == "DT":
        model = DecisionTreeClassifier(
            random_state=42, max_depth=10, min_samples_leaf=5
        )
    else:
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            max_depth=10,
            min_samples_leaf=5,
        )

    # Train and evaluate
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, average="macro"), 4),
        "Recall": round(recall_score(y_test, preds, average="macro"), 4),
        "F1": round(f1_score(y_test, preds, average="macro"), 4),
    }


# --- Step 3: Run Evaluation for Each Dataset ---
results_DT, results_RF = {}, {}

for name, path in datasets.items():
    if not os.path.exists(path):
        print(f"⚠️ {path} not found, skipping.")
        continue

    df = pd.read_csv(path)
    print(f"\n📊 Evaluating {name} using Decision Tree...")
    results_DT[name] = evaluate(df, model_type="DT")

    print(f"📊 Evaluating {name} using Random Forest...")
    results_RF[name] = evaluate(df, model_type="RF")

# --- Step 4: Combine and Save Results ---
df_DT = pd.DataFrame(results_DT).T
df_RF = pd.DataFrame(results_RF).T

combined = pd.concat([df_DT.add_prefix("DT_"), df_RF.add_prefix("RF_")], axis=1)
combined.to_csv("phase4_metrics_v2.csv")

# --- Step 5: Display Results ---
print("\n==============================")
print("📈 COMPARISON RESULTS (DT vs RF)")
print("==============================\n")
print(combined)
print("\n✅ Results saved to phase4_metrics_v2.csv")

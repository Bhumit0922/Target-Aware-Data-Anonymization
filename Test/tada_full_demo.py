# # ta_da_demo.py
# import pandas as pd
# from ta_da_demo import anon_mondrian, ta_da_anonymize
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, f1_score


# def evaluate_metrics(df, label_col):
#     """Train and evaluate a simple classifier, returning accuracy and F1-macro."""
#     X = df.drop(columns=[label_col])
#     y = df[label_col]
#     X = pd.get_dummies(X)  # one-hot encode categorical columns

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, random_state=42
#     )
#     model = RandomForestClassifier(random_state=42)
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred, average="macro")
#     return acc, f1


# def run_tada_heart():
#     # Load your dataset
#     df = pd.read_csv("heart_disease.csv")

#     # Define QIDs, Sensitive, and Label
#     qids = ["age", "sex", "cp", "trestbps", "chol"]
#     sensitive = "thalach"
#     label = "target"

#     print(f"\n✅ Loaded dataset with {len(df)} rows, {len(df.columns)} columns\n")

#     # RAW metrics
#     print("🔍 Evaluating RAW dataset...")
#     raw_acc, raw_f1 = evaluate_metrics(df, label)
#     print(f"RAW -> Accuracy: {raw_acc:.4f}, F1-macro: {raw_f1:.4f}\n")

#     # TADA anonymization
#     print("🔐 Applying TADA anonymization (k=5, l=2)...")
#     tada_df = ta_da_anonymize(df, qids, sensitive, k=5, l=2)
#     tada_acc, tada_f1 = evaluate_metrics(tada_df, label)
#     print(f"TADA -> Accuracy: {tada_acc:.4f}, F1-macro: {tada_f1:.4f}\n")

#     # Mondrian anonymization
#     print("🧩 Applying Mondrian anonymization (k=5)...")
#     anon_df = anon_mondrian(df, qids, k=5)
#     anon_acc, anon_f1 = evaluate_metrics(anon_df, label)
#     print(f"ANON -> Accuracy: {anon_acc:.4f}, F1-macro: {anon_f1:.4f}\n")

#     # Summary
#     summary = pd.DataFrame(
#         {
#             "Dataset": ["Raw", "TADA", "Anon"],
#             "Accuracy": [raw_acc, tada_acc, anon_acc],
#             "F1-macro": [raw_f1, tada_f1, anon_f1],
#         }
#     )
#     print("📊 Final Summary:\n", summary, "\n")

#     # Save to CSV
#     df.to_csv("raw_output.csv", index=False)
#     tada_df.to_csv("tada_output.csv", index=False)
#     anon_df.to_csv("anon_output.csv", index=False)
#     summary.to_csv("results_summary.csv", index=False)

#     print("💾 Saved:")
#     print(" - raw_output.csv")
#     print(" - tada_output.csv")
#     print(" - anon_output.csv")
#     print(" - results_summary.csv\n")

#     return summary


# if __name__ == "__main__":
#     run_tada_heart()


# import pandas as pd
# from ta_da_demo import (
#     anon_mondrian,
#     ta_da_anonymize,
#     evaluate_classification,
# )

# # -------------------------------
# # MAIN FUNCTION
# # -------------------------------
# def run_tada_heart():
#     # 1️⃣ Load your dataset
#     df = pd.read_csv("heart_disease.csv")

#     # 2️⃣ Define columns
#     qids = ["age", "sex", "trestbps", "chol"]
#     sensitive = "thal"
#     label = "target"

#     # 3️⃣ Create anonymized versions
#     tada_df = ta_da_anonymize(df, qids, sensitive, label=label, k=5, l=2)
#     anon_df = anon_mondrian(df, qids, sensitive, k=5)

#     # 4️⃣ Evaluate all three
#     raw_acc, raw_f1 = evaluate_classification(df, label)
#     tada_acc, tada_f1 = evaluate_classification(tada_df, label)
#     anon_acc, anon_f1 = evaluate_classification(anon_df, label)

#     # 5️⃣ Print results
#     print("\n=== Classification Results ===")
#     print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
#     print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
#     print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

#     # 6️⃣ Save all three CSVs
#     df.to_csv("raw_output.csv", index=False)
#     tada_df.to_csv("tada_output.csv", index=False)
#     anon_df.to_csv("anon_output.csv", index=False)

#     # 7️⃣ Save summary results
#     summary = pd.DataFrame({
#         "Dataset": ["Raw", "TADA", "Anon_Mondrian"],
#         "Accuracy": [raw_acc, tada_acc, anon_acc],
#         "F1_Macro": [raw_f1, tada_f1, anon_f1],
#     })
#     summary.to_csv("results_summary.csv", index=False)
#     print("\n✅ All CSVs saved successfully: raw_output.csv, tada_output.csv, anon_output.csv, results_summary.csv")

# # -------------------------------
# # RUN
# # -------------------------------
# if __name__ == "__main__":
#     run_tada_heart()


# tada_full_demo.py

# import pandas as pd
# from ta_da_demo import (
#     anon_mondrian,
#     ta_da_anonymize,
#     evaluate_classification,
# )

# # -------------------------------
# # Parameters (make them global)
# # -------------------------------
# TADA_K = 2
# TADA_L = 2
# ANON_K = 2


# # -------------------------------
# # MAIN FUNCTION
# # -------------------------------
# def run_tada_heart():
#     df = pd.read_csv("heart_disease.csv")

#     qids = ["age", "sex", "trestbps", "chol"]
#     sensitive = "thal"
#     label = "target"

#     tada_df = ta_da_anonymize(df, qids, sensitive, label=label, k=TADA_K, l=TADA_L)
#     anon_df = anon_mondrian(df, qids, sensitive, k=ANON_K)

#     raw_acc, raw_f1 = evaluate_classification(df, label)
#     tada_acc, tada_f1 = evaluate_classification(tada_df, label)
#     anon_acc, anon_f1 = evaluate_classification(anon_df, label)

#     print("\n=== Classification Results ===")
#     print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
#     print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
#     print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

#     df.to_csv("raw_output.csv", index=False)
#     tada_df.to_csv("tada_output.csv", index=False)
#     anon_df.to_csv("anon_output.csv", index=False)

#     summary = pd.DataFrame(
#         {
#             "Dataset": ["Raw", "TADA", "Anon_Mondrian"],
#             "Accuracy": [raw_acc, tada_acc, anon_acc],
#             "F1_Macro": [raw_f1, tada_f1, anon_f1],
#         }
#     )
#     summary.to_csv("results_summary.csv", index=False)
#     print("\n✅ All CSVs saved successfully.")


# if __name__ == "__main__":
#     run_tada_heart()

## This is original

# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, f1_score

# # -------------------------------
# # PARAMETERS (GLOBAL)
# # -------------------------------
# TADA_K = 3
# TADA_L = 2
# ANON_K = 3

# # -------------------------------
# # MONDRIAN ANONYMIZATION (numeric generalization)
# # -------------------------------
# def anon_mondrian(df, qids, sensitive, k=5):
#     df = df.copy()
#     for col in qids:
#         min_val, max_val = df[col].min(), df[col].max()
#         bins = np.linspace(min_val, max_val, k+1)
#         bins = np.unique(np.round(bins).astype(int))  # remove duplicates
#         if len(bins) < 2:
#             bins = np.array([int(min_val), int(max_val)])
#         labels = [f"[{bins[i]}-{bins[i+1]}]" for i in range(len(bins)-1)]
#         df[col] = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
#     return df

# # -------------------------------
# # TADA-STYLE ANONYMIZATION (numeric + small noise)
# # -------------------------------
# def ta_da_anonymize(df, qids, sensitive, label=None, k=5, l=2):
#     df = df.copy()
#     for col in qids:
#         if np.issubdtype(df[col].dtype, np.number):
#             # Add small noise and generalize to k bins
#             df[col] = df[col] + np.random.normal(0, 0.02*df[col].std(), size=len(df))
#             min_val, max_val = df[col].min(), df[col].max()
#             bins = np.linspace(min_val, max_val, k+1)
#             bins = np.unique(np.round(bins).astype(int))
#             if len(bins) < 2:
#                 bins = np.array([int(min_val), int(max_val)])
#             labels = [f"[{bins[i]}-{bins[i+1]}]" for i in range(len(bins)-1)]
#             df[col] = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
#         else:
#             # categorical columns remain same for simplicity
#             df[col] = df[col]
#     return df

# # -------------------------------
# # EVALUATION
# # -------------------------------
# def evaluate_classification(df, label):
#     X = df.drop(columns=[label])
#     y = df[label]
#     X = pd.get_dummies(X)
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#     model = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=10)
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred, average='macro')
#     return acc, f1

# # -------------------------------
# # MAIN FUNCTION
# # -------------------------------
# def run_tada_heart():
#     df = pd.read_csv("heart_disease.csv")
#     qids = ["age", "sex", "trestbps", "chol"]
#     sensitive = "thal"
#     label = "target"

#     tada_df = ta_da_anonymize(df, qids, sensitive, label=label, k=TADA_K, l=TADA_L)
#     anon_df = anon_mondrian(df, qids, sensitive, k=ANON_K)

#     raw_acc, raw_f1 = evaluate_classification(df, label)
#     tada_acc, tada_f1 = evaluate_classification(tada_df, label)
#     anon_acc, anon_f1 = evaluate_classification(anon_df, label)

#     print("\n=== Classification Results ===")
#     print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
#     print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
#     print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

#     df.to_csv("raw_output.csv", index=False)
#     tada_df.to_csv("tada_output.csv", index=False)
#     anon_df.to_csv("anon_output.csv", index=False)

#     summary = pd.DataFrame({
#         "Dataset": ["Raw", "TADA", "Anon_Mondrian"],
#         "Accuracy": [raw_acc, tada_acc, anon_acc],
#         "F1_Macro": [raw_f1, tada_f1, anon_f1],
#     })
#     summary.to_csv("results_summary.csv", index=False)
#     print("\n✅ All CSVs saved successfully.")

# if __name__ == "__main__":
#     run_tada_heart()

## here is the end of original

import pandas as pd
from ta_da_demo import ta_da_anonymize, anon_mondrian, evaluate_classification

# -------------------------------
# PARAMETERS
# -------------------------------
TADA_K = 3
TADA_L = 2
ANON_K = 3
ANON_L = 2


# -------------------------------
# MAIN RUN FUNCTION
# -------------------------------
def run_tada_heart():
    df = pd.read_csv("heart_disease.csv")
    qids = ["age", "sex", "trestbps", "chol"]
    sensitive = "thal"
    label = "target"

    tada_df = ta_da_anonymize(df, qids, sensitive, label=label, k=TADA_K, l=TADA_L)
    anon_df = anon_mondrian(df, qids, sensitive, k=ANON_K, l=ANON_L)

    raw_acc, raw_f1 = evaluate_classification(df, label)
    tada_acc, tada_f1 = evaluate_classification(tada_df, label)
    anon_acc, anon_f1 = evaluate_classification(anon_df, label)

    print("\n=== Classification Results ===")
    print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
    print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
    print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

    # Save CSVs
    df.to_csv("raw_output.csv", index=False)
    tada_df.to_csv("tada_output.csv", index=False)
    anon_df.to_csv("anon_output.csv", index=False)

    # Summary
    summary = pd.DataFrame(
        {
            "Dataset": ["Raw", "TADA", "Anon_Mondrian"],
            "Accuracy": [raw_acc, tada_acc, anon_acc],
            "F1_Macro": [raw_f1, tada_f1, anon_f1],
        }
    )
    summary.to_csv("results_summary.csv", index=False)
    print("\n✅ All CSVs saved successfully.")


# -------------------------------
# RUN SCRIPT
# -------------------------------
if __name__ == "__main__":
    run_tada_heart()

# import pandas as pd
# from ta_da_demo import ta_da_anonymize, anon_mondrian, evaluate_classification

# # -------------------------------
# # PARAMETERS
# # -------------------------------
# TADA_K = 2
# TADA_L = 2
# ANON_K = 2
# ANON_L = 2


# # -------------------------------
# # MAIN RUN FUNCTION
# # -------------------------------
# def run_tada_heart():
#     df = pd.read_csv("heart_disease.csv")
#     qids = ["age", "sex", "trestbps", "chol"]
#     sensitive = "thal"
#     label = "target"

#     tada_df = ta_da_anonymize(df, qids, sensitive, label=label, k=TADA_K, l=TADA_L)
#     anon_df = anon_mondrian(df, qids, sensitive, k=ANON_K, l=ANON_L)

#     raw_acc, raw_f1 = evaluate_classification(df, label)
#     tada_acc, tada_f1 = evaluate_classification(tada_df, label)
#     anon_acc, anon_f1 = evaluate_classification(anon_df, label)

#     print("\n=== Classification Results ===")
#     # print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
#     print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
#     print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

#     # Save CSVs
#     df.to_csv("raw_output.csv", index=False)
#     tada_df.to_csv("tada_output.csv", index=False)
#     anon_df.to_csv("anon_output.csv", index=False)

#     # Summary
#     summary = pd.DataFrame(
#         {
#             "Dataset": ["Raw", "TADA", "Anon_Mondrian"],
#             "Accuracy": [raw_acc, tada_acc, anon_acc],
#             "F1_Macro": [raw_f1, tada_f1, anon_f1],
#         }
#     )
#     summary.to_csv("results_summary.csv", index=False)
#     print("\n✅ All CSVs saved successfully.")


# # -------------------------------
# # RUN SCRIPT
# # -------------------------------
# if __name__ == "__main__":
#     run_tada_heart()

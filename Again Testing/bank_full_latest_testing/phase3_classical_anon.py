# # ------------------------------------------------------------
# # File: phase3_classical_anon.py
# # Purpose: Create a classical (target-agnostic) anonymized dataset
# # Output: bank_k_anon.csv
# # ------------------------------------------------------------

# import pandas as pd
# import numpy as np
# import os

# input_path = "bank_preprocessed.csv"

# if not os.path.exists(input_path):
#     print("❌ bank_preprocessed.csv not found. Run Phase 1 first.")
#     exit()

# print("✅ File found. Creating classical anonymization...")

# df = pd.read_csv(input_path)

# QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
# sensitive_col = "default"
# label_col = "y"

# # Simple group-based anonymization: divide dataset into chunks of size k
# k = 50  # you can change this
# groups = []
# for i in range(0, len(df), k):
#     group = df.iloc[i : i + k]
#     gen_row = {}
#     for col in QI_cols:
#         if df[col].dtype in [np.int64, np.float64]:
#             gen_row[col] = f"[{group[col].min()}-{group[col].max()}]"
#         else:
#             unique_vals = sorted(group[col].unique().tolist())
#             gen_row[col] = "{" + ", ".join(map(str, unique_vals)) + "}"
#     gen_row[sensitive_col] = (
#         "{" + ", ".join(map(str, sorted(group[sensitive_col].unique().tolist()))) + "}"
#     )
#     gen_row[label_col] = (
#         "{" + ", ".join(map(str, sorted(group[label_col].unique().tolist()))) + "}"
#     )
#     gen_row["records_represented"] = len(group)
#     groups.append(gen_row)

# anon_df = pd.DataFrame(groups)
# anon_df.to_csv("bank_k_anon.csv", index=False)
# print("✅ Classical anonymized dataset saved as bank_k_anon.csv")


# phase3_classical_anon.py (fixed)
import pandas as pd
import numpy as np
import os

input_path = "bank_preprocessed.csv"

if not os.path.exists(input_path):
    print("❌ bank_preprocessed.csv not found. Run Phase 1 first.")
    exit()

print("✅ File found. Creating classical anonymization...")

df = pd.read_csv(input_path)

QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
sensitive_col = "default"
label_col = "y"

# Ensure reproducible chunking
k = 50  # change as needed; keep consistent across scripts
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

groups = []
for i in range(0, len(df_shuffled), k):
    group = df_shuffled.iloc[i : i + k]
    gen_row = {}
    # numeric QIs -> intervals
    for col in ["age", "balance"]:
        gen_row[col] = f"[{int(group[col].min())}-{int(group[col].max())}]"
    # categorical/binary QIs -> set of unique values
    for col in ["job", "marital", "education", "housing", "loan"]:
        unique_vals = sorted(map(str, group[col].unique().tolist()))
        gen_row[col] = "{" + ", ".join(unique_vals) + "}"
    # sensitive & label distributions
    sens_vals = sorted(group[sensitive_col].unique().tolist())
    gen_row[sensitive_col] = "{" + ", ".join(map(str, sens_vals)) + "}"
    # label distribution as counts
    label_counts = group[label_col].value_counts().to_dict()
    # store as string like "{0: 40, 1: 10}"
    gen_row["label_dist"] = str(label_counts)
    gen_row[label_col] = (
        "{" + ", ".join(map(str, sorted(group[label_col].unique().tolist()))) + "}"
    )
    gen_row["records_represented"] = len(group)
    groups.append(gen_row)

anon_df = pd.DataFrame(groups)
anon_df.to_csv("bank_k_anon.csv", index=False)
print("✅ Classical anonymized grouped dataset saved as bank_k_anon.csv")

# --- Create an expanded individual-level anonymized dataset for evaluation ---
expanded_rows = []
for _, row in anon_df.iterrows():
    n = int(row["records_represented"])
    # Determine majority label (fallback to 0 if tie)
    # label_dist stored as string; convert to dict safely
    try:
        dist = eval(row["label_dist"])
    except Exception:
        dist = {}
    if dist:
        majority_label = max(dist.items(), key=lambda x: x[1])[0]
    else:
        majority_label = 0
    # repeat generalized record n times, assign majority label
    rep = row.to_dict()
    for _ in range(n):
        rep_copy = rep.copy()
        rep_copy[label_col] = majority_label
        expanded_rows.append(rep_copy)

expanded_df = pd.DataFrame(expanded_rows).reset_index(drop=True)
expanded_df.to_csv("bank_k_anon_expanded.csv", index=False)
print(
    "✅ Expanded anonymized dataset saved as bank_k_anon_expanded.csv (use this for ML eval)"
)

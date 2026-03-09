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
# k = 15  # you can change this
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


#  new code start here
# ------------------------------------------------------------
# File: phase3_classical_anon.py
# Purpose: Create a classical (target-agnostic) anonymized dataset
# Output: bank_k_anon_k{k}_l{l}.csv
# ------------------------------------------------------------

import pandas as pd, numpy as np, os, sys

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

input_path = "bank_preprocessed.csv"
if not os.path.exists(input_path):
    print("❌ Run Phase 1 first.")
    exit()

df = pd.read_csv(input_path)
QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
sensitive_col = "default"
label_col = "y"

groups, records = [], len(df)
for i in range(0, records, k):
    chunk = df.iloc[i : i + k]
    gen = {}
    for col in QI_cols:
        if df[col].dtype in [np.int64, np.float64]:
            gen[col] = f"[{chunk[col].min()}-{chunk[col].max()}]"
        else:
            gen[col] = "{" + ", ".join(sorted(map(str, chunk[col].unique()))) + "}"
    gen[sensitive_col] = (
        "{" + ", ".join(map(str, sorted(chunk[sensitive_col].unique()))) + "}"
    )
    gen[label_col] = "{" + ", ".join(map(str, sorted(chunk[label_col].unique()))) + "}"
    gen["records_represented"] = len(chunk)
    groups.append(gen)

out_file = f"bank_k_anon_k{k}_l{l}.csv"
pd.DataFrame(groups).to_csv(out_file, index=False)
print(f"✅ Classical anonymization saved ➜ {out_file}")

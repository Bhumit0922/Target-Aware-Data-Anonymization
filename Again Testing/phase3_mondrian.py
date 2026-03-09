# # ------------------------------------------------------------
# # File: phase3_mondrian.py
# # Purpose: Apply Mondrian-style group anonymization
# # Input: bank_preprocessed.csv, bank_group_assignment.csv
# # Output: bank_anonymized.csv
# # ------------------------------------------------------------

# import pandas as pd
# import numpy as np
# import os

# # --- Step 1: Load input files ---
# clean_path = "bank_preprocessed.csv"
# group_path = "bank_group_assignment.csv"

# if not os.path.exists(clean_path) or not os.path.exists(group_path):
#     print("❌ Required input files not found!")
#     print("Make sure both files exist in this folder.")
#     exit()

# print("✅ Files found. Loading datasets...")
# df = pd.read_csv(clean_path)
# groups = pd.read_csv(group_path)

# # --- Step 2: Merge group_id into main dataframe ---
# df["group_id"] = groups["group_id"]
# print(f"Loaded {len(df)} rows with group assignments.")

# # --- Step 3: Define column roles ---
# QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
# sensitive_col = "default"
# label_col = "y"

# # --- Step 4: Create a copy for anonymization ---
# df_anon = df.copy()

# # --- Step 5: Generalize each group ---
# generalized_records = []
# for gid, group in df.groupby("group_id"):
#     gen_row = {}
#     gen_row["group_id"] = gid

#     # numeric QIs -> intervals
#     for col in ["age", "balance"]:
#         min_val, max_val = group[col].min(), group[col].max()
#         gen_row[col] = f"[{min_val}-{max_val}]"

#     # categorical/binary QIs -> set of unique values
#     for col in ["job", "marital", "education", "housing", "loan"]:
#         unique_vals = sorted(group[col].unique().tolist())
#         gen_row[col] = "{" + ", ".join(map(str, unique_vals)) + "}"

#     # sensitive & label: keep as is or representative (optional)
#     gen_row[sensitive_col] = (
#         "{" + ", ".join(map(str, sorted(group[sensitive_col].unique().tolist()))) + "}"
#     )
#     gen_row[label_col] = (
#         "{" + ", ".join(map(str, sorted(group[label_col].unique().tolist()))) + "}"
#     )

#     # number of rows this represents
#     gen_row["records_represented"] = len(group)
#     generalized_records.append(gen_row)

# anon_df = pd.DataFrame(generalized_records)

# # --- Step 6: Save anonymized dataset ---
# out_path = "bank_anonymized.csv"
# anon_df.to_csv(out_path, index=False)

# # --- Step 7: Display summary ---
# print("\n✅ Mondrian anonymization complete!")
# print(f"Anonymized dataset saved ➜ {os.path.abspath(out_path)}")
# print(f"Total groups generalized: {anon_df.shape[0]}")
# print(f"Total rows represented: {df.shape[0]}")
# print("\nSample of anonymized dataset:")
# print(anon_df.head())
# print("------------------------------------------------------------")


# new code start here
# ------------------------------------------------------------
# File: phase3_mondrian.py
# Purpose: Apply TA-DA Mondrian Anonymization
# Input: bank_preprocessed.csv + group file
# Output: bank_anonymized_k{k}_l{l}.csv
# ------------------------------------------------------------

import pandas as pd, numpy as np, os, sys

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

clean_path = "bank_preprocessed.csv"
group_path = f"bank_group_assignment_k{k}_l{l}.csv"

if not os.path.exists(clean_path) or not os.path.exists(group_path):
    print("❌ Missing required input files.")
    exit()

df = pd.read_csv(clean_path)
groups = pd.read_csv(group_path)
df["group_id"] = groups["group_id"]

QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
sensitive_col = "default"
label_col = "y"

records = []
for gid, g in df.groupby("group_id"):
    rec = {"group_id": gid}
    for col in ["age", "balance"]:
        rec[col] = f"[{g[col].min()}-{g[col].max()}]"
    for col in ["job", "marital", "education", "housing", "loan"]:
        rec[col] = "{" + ", ".join(sorted(g[col].astype(str).unique())) + "}"
    rec[sensitive_col] = (
        "{" + ", ".join(map(str, sorted(g[sensitive_col].unique()))) + "}"
    )
    rec[label_col] = "{" + ", ".join(map(str, sorted(g[label_col].unique()))) + "}"
    rec["records_represented"] = len(g)
    records.append(rec)

out_path = f"bank_anonymized_k{k}_l{l}.csv"
pd.DataFrame(records).to_csv(out_path, index=False)
print(f"✅ TA-DA anonymization complete ➜ {out_path}")

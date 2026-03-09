# # ------------------------------------------------------------
# # File: phase2_partitioning.py
# # Purpose: Implement Target-Aware Partitioning (Decision Tree)
# # Input Files: bank_encoded.csv, bank_preprocessed.csv
# # Output Files: bank_group_assignment.csv, bank_groups_summary.txt
# # ------------------------------------------------------------

# import pandas as pd
# import numpy as np
# from sklearn.tree import DecisionTreeClassifier
# from collections import defaultdict
# import os

# # --- Parameters (you can tune these later) ---
# k = 5  # k-anonymity (minimum records per group)
# l = 2  # l-diversity (distinct sensitive values per group)

# # --- File Paths ---
# encoded_path = "bank_encoded.csv"
# clean_path = "bank_preprocessed.csv"

# # --- Step 1: Load Datasets ---
# if not os.path.exists(encoded_path) or not os.path.exists(clean_path):
#     print("❌ Required input files not found!")
#     print(
#         "Make sure 'bank_encoded.csv' and 'bank_preprocessed.csv' exist in this folder."
#     )
#     exit()

# print("✅ Files found. Loading datasets...")
# encoded_df = pd.read_csv(encoded_path)
# clean_df = pd.read_csv(clean_path)
# print(f"Encoded dataset shape: {encoded_df.shape}")
# print(f"Cleaned dataset shape: {clean_df.shape}")

# # --- Step 2: Define Columns ---
# sensitive_col = "default"
# label_col = "y"

# # --- Step 3: Prepare Data for Decision Tree ---
# # Drop sensitive attribute if present in encoded_df to avoid bias
# if sensitive_col in encoded_df.columns:
#     X = encoded_df.drop(columns=[sensitive_col, label_col], errors="ignore")
# else:
#     X = encoded_df.drop(columns=[label_col], errors="ignore")

# y = encoded_df[label_col]

# # --- Step 4: Train Target-Aware Decision Tree ---
# print("\n🌳 Training Decision Tree (Target-Aware Partitioning)...")
# clf = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=k, random_state=42)
# clf.fit(X, y)
# print(f"✅ Model trained. Tree Depth: {clf.get_depth()} | Leaves: {clf.get_n_leaves()}")

# # --- Step 5: Assign each record to a tree leaf (group) ---
# leaf_ids = clf.apply(X)
# clean_df["group_id"] = leaf_ids

# # --- Step 6: Check l-diversity (distinct sensitive values per group) ---
# group_summary = []
# for gid, group in clean_df.groupby("group_id"):
#     size = len(group)
#     distinct_sensitive = group[sensitive_col].nunique()
#     group_summary.append(
#         {"group_id": gid, "size": size, "distinct_sensitive": distinct_sensitive}
#     )

# summary_df = pd.DataFrame(group_summary)
# print("\n📊 Initial Group Summary (before enforcing l-diversity):")
# print(summary_df.head())

# # --- Step 7: Enforce l-diversity by merging under-diverse groups ---
# # Simple merging: reassign under-diverse leaves to parent node
# # (For simplicity we simulate merging using thresholding)
# failing_groups = summary_df[
#     (summary_df["distinct_sensitive"] < l) | (summary_df["size"] < k)
# ]

# if failing_groups.empty:
#     print("\n✅ All groups satisfy (k, l)-diversity constraints.")
# else:
#     print(
#         f"\n⚠️ {len(failing_groups)} groups failed to meet (k, l)-diversity. They will be merged."
#     )
#     # Merge logic: assign such records to a new 'merged' group (-1)
#     clean_df.loc[clean_df["group_id"].isin(failing_groups["group_id"]), "group_id"] = -1

# # --- Step 8: Save group assignments ---
# out_assign = "bank_group_assignment.csv"
# out_summary = "bank_groups_summary.txt"

# clean_df[["group_id"]].to_csv(out_assign, index=False)

# with open(out_summary, "w") as f:
#     f.write("Group ID | Size | Distinct Sensitive Values\n")
#     f.write("------------------------------------------\n")
#     for _, row in summary_df.iterrows():
#         f.write(
#             f"{int(row['group_id'])} | {row['size']} | {row['distinct_sensitive']}\n"
#         )

# print(f"\n✅ Saved group assignments ➜ {os.path.abspath(out_assign)}")
# print(f"✅ Saved group summary ➜ {os.path.abspath(out_summary)}")

# # --- Step 9: Final Summary ---
# print("\n📈 Final Summary:")
# print(f"Total groups formed: {clean_df['group_id'].nunique()}")
# print(
#     f"Groups with < {k} records or < {l} sensitive values were merged to group_id = -1"
# )
# print("------------------------------------------------------------")


#  New code starts here

# ------------------------------------------------------------
# File: phase2_partitioning.py
# Purpose: Implement Target-Aware Partitioning (Decision Tree)
# Input Files: bank_encoded.csv, bank_preprocessed.csv
# Output Files: bank_group_assignment_k{k}_l{l}.csv, bank_groups_summary_k{k}_l{l}.txt
# ------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import os, sys

# Get k, l values (default)
k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
l = int(sys.argv[2]) if len(sys.argv) > 2 else 2

encoded_path = "bank_encoded.csv"
clean_path = "bank_preprocessed.csv"

if not os.path.exists(encoded_path) or not os.path.exists(clean_path):
    print("❌ Required input files not found!")
    exit()

print(f"\n🌳 Running Target-Aware Partitioning (k={k}, l={l})...")
encoded_df = pd.read_csv(encoded_path)
clean_df = pd.read_csv(clean_path)

sensitive_col = "default"
label_col = "y"

X = encoded_df.drop(columns=[sensitive_col, label_col], errors="ignore")
y = encoded_df[label_col]

clf = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=k, random_state=42)
clf.fit(X, y)
leaf_ids = clf.apply(X)
clean_df["group_id"] = leaf_ids

# group summary
summary = clean_df.groupby("group_id")[sensitive_col].nunique().reset_index()
summary.columns = ["group_id", "distinct_sensitive"]
summary["size"] = clean_df.groupby("group_id")[sensitive_col].size().values

# enforce l-diversity
under_div = summary[(summary["distinct_sensitive"] < l) | (summary["size"] < k)]
if not under_div.empty:
    clean_df.loc[clean_df["group_id"].isin(under_div["group_id"]), "group_id"] = -1

out_assign = f"bank_group_assignment_k{k}_l{l}.csv"
out_summary = f"bank_groups_summary_k{k}_l{l}.txt"

clean_df[["group_id"]].to_csv(out_assign, index=False)
summary.to_csv(out_summary.replace(".txt", ".csv"), index=False)

print(f"✅ Partitioning done: {out_assign}")

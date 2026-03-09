# ------------------------------------------------------------
# File: phase1_preprocessing.py
# Purpose: Load, clean, and encode the Bank dataset (bank-full.csv)
# Input Path: ./bank-full/bank-full.csv
# Output Files:
#   - bank_preprocessed.csv  (cleaned dataset)
#   - bank_encoded.csv       (encoded dataset for ML)
# ------------------------------------------------------------

import os
import pandas as pd
import numpy as np

# --- 1️⃣ Locate the dataset ---
dataset_path = os.path.join("bank-full", "../bank/bank-full.csv")

if not os.path.exists(dataset_path):
    print("❌ bank-full.csv not found!")
    print("Please check that the file exists here:")
    print(dataset_path)
    exit()

print(f"✅ Dataset found: {dataset_path}")
df = pd.read_csv(dataset_path, sep=";")

# --- 2️⃣ Print summary (no full dataset shown) ---
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")
print("Columns Found:", list(df.columns))

# --- 3️⃣ Define attribute roles (as per TA_DA plan) ---
QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]
sensitive_col = "default"
label_col = "y"

# --- 4️⃣ Basic cleaning ---
for c in df.select_dtypes(include=["object"]).columns:
    df[c] = df[c].astype(str).str.strip()

# Convert 'yes'/'no' to 1/0 for binary columns
binary_cols = [sensitive_col, "housing", "loan", label_col]
for c in binary_cols:
    if c in df.columns:
        df[c] = df[c].replace({"yes": 1, "no": 0}).astype(int)

# --- 5️⃣ Keep only necessary columns ---
keep_cols = QI_cols + [sensitive_col, label_col]
missing = [c for c in keep_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

df_small = df[keep_cols].copy()

# --- 6️⃣ Encode categorical QIs for modeling ---
df_encoded = pd.get_dummies(
    df_small, columns=["job", "marital", "education"], drop_first=False
)

# Ensure numeric QIs are numeric & handle missing
for col in ["age", "balance"]:
    df_encoded[col] = pd.to_numeric(df_encoded[col], errors="coerce")
    if df_encoded[col].isnull().any():
        median_val = df_encoded[col].median()
        df_encoded[col].fillna(median_val, inplace=True)
        print(f"Filled missing values in '{col}' with median = {median_val}")

# --- 7️⃣ Save preprocessed outputs in same folder as script ---
out_clean = "bank_preprocessed.csv"
out_encoded = "bank_encoded.csv"

df_small.to_csv(out_clean, index=False)
df_encoded.to_csv(out_encoded, index=False)

# --- 8️⃣ Summary of results ---
print("\n✅ Preprocessing complete!")
print(f"Saved cleaned dataset ➜ {os.path.abspath(out_clean)}")
print(f"Saved encoded dataset ➜ {os.path.abspath(out_encoded)}")
print(f"Cleaned dataset shape: {df_small.shape}")
print(f"Encoded dataset shape: {df_encoded.shape}")
print("------------------------------------------------------------")

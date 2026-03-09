import pandas as pd
import numpy as np

# === Step 1: Load datasets ===
df_raw = pd.read_csv("nursery-data.csv")  # your original file
df_tada = pd.read_csv("nursery_tada_output_l3_k2.csv")  # your TA-DA anonymized file

# === Step 2: Compute the global distribution of 'social' in raw data ===
global_dist = df_raw["social"].value_counts(normalize=True).sort_index()
print("\nGlobal distribution (raw dataset):")
print(global_dist)

# === Step 3: Compute the local distribution of 'social' in the anonymized dataset ===
local_dist = (
    df_tada["social"]
    .value_counts(normalize=True)
    .reindex(global_dist.index, fill_value=0)
)
print("\nLocal distribution (TA-DA anonymized dataset):")
print(local_dist)

# === Step 4: Compute EMD ===
cdf1 = np.cumsum(local_dist.values)
cdf2 = np.cumsum(global_dist.values)
emd = np.sum(np.abs(cdf1 - cdf2)) / len(global_dist)
print(f"\nEarth Mover's Distance (EMD) between raw and anonymized: {emd:.4f}")

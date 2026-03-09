# ------------------------------------------------------------
# File: phase4_clustering_k_variation.py
# Purpose: Evaluate clustering performance (ARI, NMI) for RAW, ANON, TA-DA datasets
#          by varying k (number of clusters) while keeping l=1 fixed.
# Input: bank.csv (RAW), bank_anon.csv (ANON), bank_tada.csv (TA-DA)
# Output: phase4_clustering_k_variation.csv, ARI_vs_k.png, NMI_vs_k.png
# ------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt

# --------------------- CONFIG ---------------------
RAW_FILE = "bank_encoded.csv"
ANON_FILE = "bank_k_anon.csv"
TADA_FILE = "bank_anonymized.csv"

LABEL_COL = "y"
K_VALUES = [2, 5, 10, 15, 25, 50]
L_VALUE = 1  # Fixed


# --------------------- HELPERS ---------------------
# def load_and_prepare(path):
#     """Load dataset, encode categorical, and return (X, y)."""
#     df = pd.read_csv(path)
#     if LABEL_COL not in df.columns:
#         raise ValueError(f"'{LABEL_COL}' column missing in {path}")

#     # Encode label (yes/no or 1/0)
#     y = df[LABEL_COL].replace({"yes": 1, "no": 0}).astype(int)

#     # Encode categorical features
#     X = df.drop(columns=[LABEL_COL]).copy()
#     for c in X.columns:
#         if X[c].dtype == "object":
#             X[c] = LabelEncoder().fit_transform(X[c].astype(str))
#     return X, y


def load_and_prepare(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.dropna()

    if "y" not in df.columns:
        raise ValueError(f"'y' column not found in {path}")

    # Clean label column
    y = df["y"].astype(str)
    # Remove braces and spaces
    y = y.str.replace("{", "", regex=False).str.replace("}", "", regex=False)
    y = y.str.replace("[", "", regex=False).str.replace("]", "", regex=False)
    y = y.str.replace(" ", "", regex=False)

    # If multiple values like '0,1' exist, take the first one
    y = y.apply(lambda val: val.split(",")[0] if "," in val else val)

    # Map yes/no and string numbers
    y = y.replace({"yes": 1, "no": 0, "1": 1, "0": 0})

    # Convert safely to int (invalid entries become NaN)
    y = pd.to_numeric(y, errors="coerce").fillna(0).astype(int)

    X = df.drop(columns=["y"])
    X = pd.get_dummies(X, drop_first=True)

    return X, y


def compute_clustering_metrics(X, y, k):
    """Compute ARI and NMI for given k using KMeans."""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    ari = adjusted_rand_score(y, cluster_labels)
    nmi = normalized_mutual_info_score(y, cluster_labels)
    return ari, nmi


def evaluate_dataset(path, label):
    """Evaluate dataset for multiple k values."""
    print(f"\n🔹 Evaluating {label} dataset")
    X, y = load_and_prepare(path)
    results = []
    for k in K_VALUES:
        ari, nmi = compute_clustering_metrics(X, y, k)
        print(f"   k={k}: ARI={ari:.4f}, NMI={nmi:.4f}")
        results.append((k, ari, nmi))
    return pd.DataFrame(results, columns=["k", f"{label}_ARI", f"{label}_NMI"])


# --------------------- MAIN ---------------------
def main():
    print("✅ Starting clustering performance analysis (varying k, l=1 fixed)...")

    # Evaluate for each dataset
    raw_df = evaluate_dataset(RAW_FILE, "RAW")
    anon_df = evaluate_dataset(ANON_FILE, "ANON")
    tada_df = evaluate_dataset(TADA_FILE, "TA-DA")

    # Merge all results
    merged = raw_df.merge(anon_df, on="k").merge(tada_df, on="k")
    merged.to_csv("phase4_clustering_k_variation.csv", index=False)
    print("\n✅ Saved results -> phase4_clustering_k_variation.csv")
    print(merged)

    # ---------------- Plot ARI vs k ----------------
    plt.figure(figsize=(8, 5))
    plt.plot(merged["k"], merged["RAW_ARI"], marker="o", label="RAW")
    plt.plot(merged["k"], merged["ANON_ARI"], marker="o", label="ANON")
    plt.plot(merged["k"], merged["TA-DA_ARI"], marker="o", label="TA-DA")
    plt.title("ARI vs k (l=1)")
    plt.xlabel("k (Number of Clusters)")
    plt.ylabel("ARI (Adjusted Rand Index)")
    plt.legend()
    plt.grid(True)
    plt.savefig("ARI_vs_k.png", dpi=300)
    print("📊 Saved ARI_vs_k.png")

    # ---------------- Plot NMI vs k ----------------
    plt.figure(figsize=(8, 5))
    plt.plot(merged["k"], merged["RAW_NMI"], marker="o", label="RAW")
    plt.plot(merged["k"], merged["ANON_NMI"], marker="o", label="ANON")
    plt.plot(merged["k"], merged["TA-DA_NMI"], marker="o", label="TA-DA")
    plt.title("NMI vs k (l=1)")
    plt.xlabel("k (Number of Clusters)")
    plt.ylabel("NMI (Normalized Mutual Information)")
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(True)
    plt.savefig("NMI_vs_k.png", dpi=300)
    print("📊 Saved NMI_vs_k.png")

    print("\n✅ Clustering analysis complete!")


if __name__ == "__main__":
    main()

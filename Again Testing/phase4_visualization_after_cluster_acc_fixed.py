# ------------------------------------------------------------
# File: phase4_clustering_evaluation.py
# Purpose: Evaluate clustering quality (ARI & NMI) for RAW, ANON, and TA-DA datasets
# Input: bank_encoded.csv, bank_k_anon.csv, bank_anonymized.csv
# Output: phase4_clustering_metrics.csv, phase4_ari_nmi_plots.png
# ------------------------------------------------------------

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# -------------------------------
# Configuration
# -------------------------------
DATASETS = {
    "RAW": "bank_encoded.csv",
    "ANON": "bank_k_anon.csv",
    "TA-DA": "bank_anonymized.csv",
}
LABEL_COL = "y"
K_VALUES = [3, 5, 8, 10, 15, 20]  # vary k (number of clusters)
RANDOM_STATE = 42


# -------------------------------
# Helper: Clean and Prepare
# -------------------------------
def prepare_dataset(path):
    df = pd.read_csv(path)
    df = df.copy()
    if LABEL_COL not in df.columns:
        raise ValueError(f"'{LABEL_COL}' column missing in {path}")
    y_true = df[LABEL_COL]
    X = df.drop(columns=[LABEL_COL])
    # Encode categorical variables if needed
    X = pd.get_dummies(X, drop_first=True)
    return X, y_true


# -------------------------------
# Evaluate ARI & NMI for a dataset
# -------------------------------
def evaluate_clustering(X, y_true, k_values):
    ari_scores, nmi_scores = [], []
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE)
        labels = kmeans.fit_predict(X)
        ari = adjusted_rand_score(y_true, labels)
        nmi = normalized_mutual_info_score(y_true, labels)
        ari_scores.append(ari)
        nmi_scores.append(nmi)
    return ari_scores, nmi_scores


# -------------------------------
# Main evaluation
# -------------------------------
def main():
    all_results = []

    for name, path in DATASETS.items():
        if not os.path.exists(path):
            print(f"⚠️ {path} not found, skipping {name}")
            continue

        print(f"📊 Evaluating {name} dataset...")
        X, y_true = prepare_dataset(path)
        ari_scores, nmi_scores = evaluate_clustering(X, y_true, K_VALUES)

        for k, ari, nmi in zip(K_VALUES, ari_scores, nmi_scores):
            all_results.append([name, k, ari, nmi])

    results_df = pd.DataFrame(all_results, columns=["Dataset", "k", "ARI", "NMI"])
    results_df.to_csv("phase4_clustering_metrics.csv", index=False)
    print("\n✅ Saved results to phase4_clustering_metrics.csv\n")
    print(results_df)

    # -------------------------------
    # Visualization
    # -------------------------------
    plt.figure(figsize=(10, 5))
    for dataset in results_df["Dataset"].unique():
        subset = results_df[results_df["Dataset"] == dataset]
        plt.plot(subset["k"], subset["ARI"], marker="o", label=f"{dataset} (ARI)")
    plt.title("Adjusted Rand Index (ARI) vs Number of Clusters (k)")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("ARI Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("phase4_ari_plot.png")
    plt.show()

    plt.figure(figsize=(10, 5))
    for dataset in results_df["Dataset"].unique():
        subset = results_df[results_df["Dataset"] == dataset]
        plt.plot(subset["k"], subset["NMI"], marker="o", label=f"{dataset} (NMI)")
    plt.title("Normalized Mutual Information (NMI) vs Number of Clusters (k)")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("NMI Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("phase4_nmi_plot.png")
    plt.show()


if __name__ == "__main__":
    main()

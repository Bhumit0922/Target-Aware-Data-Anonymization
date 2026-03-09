# dp_tada_final.py
# Implements TA_DA pipeline with Differentially Private K-Means (DPLloyd)
# Reference: "Differentially Private k-Means Clustering" (Su et al., 2015)
#             + Target-Aware Data Anonymization (TA_DA) pipeline.

import math
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================
# ---- CONFIGURATION -----------
# ==============================
FILE_PATH = "nursery-data.csv"
SENSITIVE_ATTRIBUTE = "class"

CLUSTERING_COLS = [
    "parents",
    "has_nurs",
    "form",
    "childern",
    "housing",
    "finance",
    "social",
    "health",
]
CATEGORICAL_COLS = CLUSTERING_COLS[:]

K_VAL = 10
L_VAL = 2
DOWNSTREAM_N_CLUSTERS = 5
RANDOM_STATE = 42
NORMALIZATION_R = 1.0

# output file templates
TADA_OUTPUT_FILE_TEMPLATE = "tada_anonymized_eps{eps:.3f}.csv"


# ==============================
# ---- PREPROCESSING -----------
# ==============================
def preprocess_data(df, clustering_cols, categorical_cols):
    df_processed = (
        df[clustering_cols + [SENSITIVE_ATTRIBUTE]]
        .copy()
        .dropna()
        .reset_index(drop=True)
    )
    sa_series = df_processed[SENSITIVE_ATTRIBUTE].copy().reset_index(drop=True)

    encoders = {}
    for col in categorical_cols:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col]) + 1
            encoders[col] = le

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_processed[clustering_cols])

    return X_scaled, sa_series, scaler, encoders


# ==============================
# ---- DP K-MEANS --------------
# ==============================
def dp_kmeans_dplloyd_stable(
    X, n_clusters, epsilon, iters=1, r=1.0, random_state=None, count_clip_floor=1.0
):
    """
    Stable Differentially Private K-Means (DPLloyd-style)
    - fewer iterations
    - clips small noisy counts
    - uses kmeans++ initialization for stability
    """
    rng = np.random.RandomState(random_state)
    N, d = X.shape

    # normalize X to [-r, r]
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    denom = X_max - X_min
    denom[denom == 0] = 1.0
    X_norm = (X - X_min) / denom
    X_norm = X_norm * 2 * r - r

    # kmeans++ initialization
    km_init = KMeans(
        n_clusters=n_clusters, init="k-means++", n_init=1, random_state=random_state
    )
    km_init.fit(X_norm)
    centroids = km_init.cluster_centers_.copy()

    if iters <= 0:
        iters = 1
    eps_per_iter = epsilon / iters

    for t in range(iters):
        # assign
        dists = np.linalg.norm(X_norm[:, None, :] - centroids[None, :, :], axis=2)
        assignments = np.argmin(dists, axis=1)

        counts = np.zeros(n_clusters, dtype=float)
        sums = np.zeros((n_clusters, d), dtype=float)
        for j in range(n_clusters):
            idx = np.where(assignments == j)[0]
            if idx.size > 0:
                counts[j] = idx.size
                sums[j, :] = X_norm[idx].sum(axis=0)

        scale_count = 1.0 / max(eps_per_iter, 1e-12)
        scale_sum = (2.0 * r) / max(eps_per_iter, 1e-12)
        noisy_counts = counts + np.random.laplace(0, scale_count, size=counts.shape)
        noisy_sums = sums + np.random.laplace(0, scale_sum, size=sums.shape)

        noisy_counts_clipped = np.maximum(noisy_counts, count_clip_floor)
        for j in range(n_clusters):
            centroids[j, :] = noisy_sums[j, :] / noisy_counts_clipped[j]

    # map back to original scale
    centroids_orig = (centroids + r) / (2 * r) * denom + X_min
    final_dists = np.linalg.norm(X[:, None, :] - centroids_orig[None, :, :], axis=2)
    labels = np.argmin(final_dists, axis=1)
    return centroids_orig, labels


# ==============================
# ---- L-DIVERSITY UTILS -------
# ==============================
def get_cluster_l_diversity(indices, sa_series):
    if len(indices) == 0:
        return 0
    return sa_series.iloc[indices].nunique()


def apply_l_diversity_postprocess(X, labels, sa_series, k_val, l_val):
    unique_labels = np.unique(labels)
    clusters = {}
    for label in unique_labels:
        indices = np.where(labels == label)[0]
        if len(indices) == 0:
            continue
        clusters[label] = {
            "indices": indices,
            "centroid": X[indices].mean(axis=0),
            "l_div": get_cluster_l_diversity(indices, sa_series),
            "label": label,
        }

    while True:
        failing_clusters = [info for info in clusters.values() if info["l_div"] < l_val]
        if not failing_clusters:
            break
        cluster_to_fix = failing_clusters[0]
        candidates = []
        min_dist = float("inf")
        for target_label, target_info in clusters.items():
            if target_label == cluster_to_fix["label"]:
                continue
            dist = np.linalg.norm(cluster_to_fix["centroid"] - target_info["centroid"])
            if dist < min_dist:
                min_dist = dist
                candidates = [target_info]
            elif dist == min_dist:
                candidates.append(target_info)
        if not candidates:
            break
        target_cluster = sorted(candidates, key=lambda c: c["l_div"], reverse=True)[0]
        merged_indices = np.concatenate(
            [cluster_to_fix["indices"], target_cluster["indices"]]
        )
        clusters[target_cluster["label"]] = {
            "indices": merged_indices,
            "centroid": X[merged_indices].mean(axis=0),
            "l_div": get_cluster_l_diversity(merged_indices, sa_series),
            "label": target_cluster["label"],
        }
        del clusters[cluster_to_fix["label"]]
    return [info["indices"] for info in clusters.values()]


# ==============================
# ---- ANONYMIZATION HELPERS ---
# ==============================
def get_groups_from_labels(X, labels):
    groups = []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        if len(idx) > 0:
            groups.append(idx)
    return groups


def anonymize_data(X, cluster_groups):
    X_anonymized = np.empty_like(X)
    for g in cluster_groups:
        if len(g) == 0:
            continue
        valid_idx = [i for i in g if i < len(X)]
        if not valid_idx:
            continue
        centroid = X[valid_idx].mean(axis=0)
        X_anonymized[valid_idx, :] = centroid
    return X_anonymized


def run_downstream_task(X_anonymized):
    kmeans_down = KMeans(
        n_clusters=DOWNSTREAM_N_CLUSTERS, random_state=RANDOM_STATE, n_init=10
    )
    return kmeans_down.fit_predict(X_anonymized)


# ==============================
# ---- MAIN: DP + TA_DA --------
# ==============================
def run_dp_tada_repeated(epsilons, n_runs=5, save_outputs=True):
    df = pd.read_csv(FILE_PATH)
    X_scaled, sa_series, scaler, enc = preprocess_data(
        df, CLUSTERING_COLS, CATEGORICAL_COLS
    )
    sa_series = sa_series.reset_index(drop=True)

    # Ground truth clustering
    C_raw = KMeans(
        n_clusters=DOWNSTREAM_N_CLUSTERS, random_state=RANDOM_STATE, n_init=10
    ).fit_predict(X_scaled)
    n_clusters_phase1 = max(1, len(X_scaled) // (2 * K_VAL))

    print(f"Running TA_DA with DP K-Means (DPLloyd)")
    print(f"Records: {len(X_scaled)}, Clusters per phase1: {n_clusters_phase1}")

    ari_results = {eps: [] for eps in epsilons}
    nmi_results = {eps: [] for eps in epsilons}

    for eps in epsilons:
        print(f"\n--- E = {eps:.3f} ---")
        for run in range(n_runs):
            seed = RANDOM_STATE + run
            centroids, labels = dp_kmeans_dplloyd_stable(
                X_scaled,
                n_clusters_phase1,
                epsilon=eps,
                iters=1,
                r=NORMALIZATION_R,
                random_state=seed,
                count_clip_floor=1.0,
            )

            tada_groups = apply_l_diversity_postprocess(
                X_scaled, labels, sa_series, K_VAL, L_VAL
            )
            X_tada_anon = anonymize_data(X_scaled, tada_groups)
            C_tada = run_downstream_task(X_tada_anon)

            ari = adjusted_rand_score(C_raw, C_tada)
            nmi = normalized_mutual_info_score(C_raw, C_tada)
            ari_results[eps].append(ari)
            nmi_results[eps].append(nmi)

        print(
            f"E={eps:.3f} -> mean ARI={np.mean(ari_results[eps]):.4f}, NMI={np.mean(nmi_results[eps]):.4f}"
        )

        # save one representative anonymized dataset
        if save_outputs:
            fname = TADA_OUTPUT_FILE_TEMPLATE.format(eps=eps)
            df_out = pd.DataFrame(X_tada_anon, columns=CLUSTERING_COLS)
            df_out[SENSITIVE_ATTRIBUTE] = sa_series
            df_out.to_csv(fname, index=False)

    # Plot mean ± std
    eps_list = sorted(epsilons)
    ari_means = [np.mean(ari_results[e]) for e in eps_list]
    ari_stds = [np.std(ari_results[e]) for e in eps_list]
    nmi_means = [np.mean(nmi_results[e]) for e in eps_list]
    nmi_stds = [np.std(nmi_results[e]) for e in eps_list]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.errorbar(
        eps_list, ari_means, yerr=ari_stds, marker="o", capsize=4, label="ARI mean±std"
    )
    plt.xscale("log")
    plt.xlabel("ε (log scale)")
    plt.ylabel("ARI")
    plt.title("ARI vs ε (TA_DA-DP)")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.errorbar(
        eps_list, nmi_means, yerr=nmi_stds, marker="o", capsize=4, label="NMI mean±std"
    )
    plt.xscale("log")
    plt.xlabel("ε (log scale)")
    plt.ylabel("NMI")
    plt.title("NMI vs ε (TA_DA-DP)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return ari_results, nmi_results


# ==============================
# ---- EXECUTION ---------------
# ==============================
if __name__ == "__main__":
    # Try eps in log scale to visualize trade-off
    epsilons = [0.01, 0.05, 0.1, 0.5, 1.0]
    run_dp_tada_repeated(epsilons, n_runs=15, save_outputs=True)

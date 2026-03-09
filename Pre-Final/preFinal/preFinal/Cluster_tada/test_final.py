# """
# TA_DA (Target-Aware Data Anonymization) for Clustering
# Extended version comparing:
#  - TA-DA (k, ℓ)
#  - TA-DA + t-closeness (k, ℓ, t)
# Dataset: Marketing (Train.csv)
# """

# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.cluster import KMeans
# from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
# import matplotlib.pyplot as plt
# from typing import Dict, List, Tuple
# import warnings

# warnings.filterwarnings("ignore")


# # =====================================================================
# # 1) PREPROCESSING
# # =====================================================================


# def preprocess_data(df, sensitive_col, categorical_cols):
#     df = df.copy()
#     sensitive_raw = df[sensitive_col].values
#     df_features = df.drop(columns=[sensitive_col])

#     label_encoders = {}
#     for col in categorical_cols:
#         if col in df_features.columns:
#             le = LabelEncoder()
#             df_features[col] = le.fit_transform(df_features[col].astype(str))
#             label_encoders[col] = le

#     df_features = df_features.apply(pd.to_numeric)
#     scaler = StandardScaler()
#     X_raw = scaler.fit_transform(df_features)

#     return X_raw, sensitive_raw


# # =====================================================================
# # 2) INITIAL CLUSTERING
# # =====================================================================


# def initial_clustering(X, k, random_state=42):
#     n_samples = X.shape[0]
#     n_clusters = max(1, n_samples // (2 * k))
#     km = KMeans(
#         n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300
#     )
#     labels = km.fit_predict(X)
#     centroids = km.cluster_centers_
#     return labels, centroids


# # =====================================================================
# # 3) (k, ℓ)-COMPLIANCE MERGING
# # =====================================================================


# def kl_postprocessing(X, initial_labels, sensitive_values, k, ell):
#     clusters = {}
#     for idx, lbl in enumerate(initial_labels):
#         clusters.setdefault(lbl, []).append(idx)
#     centroids = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}

#     while True:
#         violating = []
#         for cid, idxs in clusters.items():
#             if len(idxs) < k or len(set(sensitive_values[idxs])) < ell:
#                 violating.append(cid)
#         if not violating:
#             break
#         cid = violating[0]
#         cA = centroids[cid]
#         best, min_dist = None, float("inf")
#         for other in clusters:
#             if other == cid:
#                 continue
#             dist = np.linalg.norm(cA - centroids[other])
#             if dist < min_dist:
#                 best, min_dist = other, dist
#         clusters[best].extend(clusters[cid])
#         del clusters[cid]
#         centroids[best] = X[clusters[best]].mean(axis=0)
#     return clusters


# # =====================================================================
# # 4) t-CLOSENESS ENFORCEMENT
# # =====================================================================


# def emd_distance(dist1, dist2):
#     cdf1, cdf2 = np.cumsum(dist1), np.cumsum(dist2)
#     return np.sum(np.abs(cdf1 - cdf2)) / len(dist1)


# def enforce_t_closeness(X, sensitive_values, clusters, t):
#     global_dist = pd.Series(sensitive_values).value_counts(normalize=True).sort_index()
#     valid_clusters, violating = {}, []

#     for cid, idxs in clusters.items():
#         local_dist = (
#             pd.Series(sensitive_values[idxs])
#             .value_counts(normalize=True)
#             .reindex(global_dist.index, fill_value=0)
#         )
#         emd = emd_distance(local_dist.values, global_dist.values)
#         if emd <= t:
#             valid_clusters[cid] = idxs
#         else:
#             violating.extend(idxs)

#     if violating:
#         print(f"[info] merged {len(violating)} records to enforce t-closeness")
#         cid_new = max(valid_clusters.keys(), default=0) + 1
#         valid_clusters[cid_new] = violating

#     return valid_clusters


# # =====================================================================
# # 5) ANONYMIZE WITH CENTROIDS
# # =====================================================================


# def anonymize_with_centroids(X, clusters):
#     X_anon = X.copy()
#     for cid, idxs in clusters.items():
#         centroid = X[idxs].mean(axis=0)
#         X_anon[idxs] = centroid
#     return X_anon


# # =====================================================================
# # 6) PARTITION DATASET (simulate multiple data controllers)
# # =====================================================================


# def partition_dataset(X, sensitive_values, n_partitions, random_state=42):
#     np.random.seed(random_state)
#     n_samples = len(X)
#     indices = np.random.permutation(n_samples)
#     size = n_samples // n_partitions
#     partitions = []
#     for i in range(n_partitions):
#         start, end = i * size, (i + 1) * size if i < n_partitions - 1 else n_samples
#         idxs = indices[start:end]
#         partitions.append((X[idxs], sensitive_values[idxs], idxs))
#     return partitions


# # =====================================================================
# # 7) EVALUATION
# # =====================================================================


# def evaluate_tada_and_tada_t(
#     X_raw,
#     sensitive_values,
#     k_values,
#     ell,
#     t_value,
#     n_partitions=3,
#     n_downstream_clusters=5,
#     n_runs=3,
#     random_state_base=42,
# ):
#     ari_tada_all, nmi_tada_all = {k: [] for k in k_values}, {k: [] for k in k_values}
#     ari_tada_t_all, nmi_tada_t_all = {k: [] for k in k_values}, {
#         k: [] for k in k_values
#     }

#     for run in range(n_runs):
#         random_state = random_state_base + run
#         print(f"\n{'='*70}\nRun {run+1}/{n_runs} (seed={random_state})\n{'='*70}")
#         base_kmeans = KMeans(
#             n_clusters=n_downstream_clusters, random_state=random_state, n_init=10
#         )
#         raw_labels = base_kmeans.fit_predict(X_raw)
#         partitions = partition_dataset(
#             X_raw, sensitive_values, n_partitions, random_state
#         )

#         for k in k_values:
#             print(f"\nk={k}:")
#             tada_parts, tada_t_parts = [], []

#             for X_part, sens_part, orig_idx in partitions:
#                 # TA-DA (k,l)
#                 init_labels, _ = initial_clustering(X_part, k, random_state)
#                 clusters = kl_postprocessing(X_part, init_labels, sens_part, k, ell)
#                 X_tada = anonymize_with_centroids(X_part, clusters)
#                 tada_parts.append((X_tada, orig_idx))

#                 # TA-DA + t-closeness
#                 clusters_t = enforce_t_closeness(X_part, sens_part, clusters, t_value)
#                 X_tada_t = anonymize_with_centroids(X_part, clusters_t)
#                 tada_t_parts.append((X_tada_t, orig_idx))

#             # Reconstruct
#             X_tada_full, X_tada_t_full = np.zeros_like(X_raw), np.zeros_like(X_raw)
#             for Xa, idx in tada_parts:
#                 X_tada_full[idx] = Xa
#             for Xa, idx in tada_t_parts:
#                 X_tada_t_full[idx] = Xa

#             # Downstream clustering
#             km_tada = KMeans(
#                 n_clusters=n_downstream_clusters, random_state=random_state, n_init=10
#             )
#             km_tada_t = KMeans(
#                 n_clusters=n_downstream_clusters, random_state=random_state, n_init=10
#             )
#             labels_tada = km_tada.fit_predict(X_tada_full)
#             labels_tada_t = km_tada_t.fit_predict(X_tada_t_full)

#             # Metrics
#             ari_tada = adjusted_rand_score(raw_labels, labels_tada)
#             nmi_tada = normalized_mutual_info_score(raw_labels, labels_tada)
#             ari_tada_t = adjusted_rand_score(raw_labels, labels_tada_t)
#             nmi_tada_t = normalized_mutual_info_score(raw_labels, labels_tada_t)

#             ari_tada_all[k].append(ari_tada)
#             nmi_tada_all[k].append(nmi_tada)
#             ari_tada_t_all[k].append(ari_tada_t)
#             nmi_tada_t_all[k].append(nmi_tada_t)

#             print(
#                 f"TA-DA: ARI={ari_tada:.4f}, NMI={nmi_tada:.4f} | "
#                 f"+t-closeness: ARI={ari_tada_t:.4f}, NMI={nmi_tada_t:.4f}"
#             )

#     ari_tada_mean = [np.mean(ari_tada_all[k]) for k in k_values]
#     nmi_tada_mean = [np.mean(nmi_tada_all[k]) for k in k_values]
#     ari_tada_t_mean = [np.mean(ari_tada_t_all[k]) for k in k_values]
#     nmi_tada_t_mean = [np.mean(nmi_tada_t_all[k]) for k in k_values]

#     return ari_tada_mean, nmi_tada_mean, ari_tada_t_mean, nmi_tada_t_mean


# # =====================================================================
# # 8) PLOTTING
# # =====================================================================


# def plot_results(
#     k_values, ari_tada, nmi_tada, ari_tada_t, nmi_tada_t, ell, t_value, dataset_name
# ):
#     plt.rcParams.update(
#         {
#             "font.size": 11,
#             "axes.labelsize": 12,
#             "axes.titlesize": 13,
#             "legend.fontsize": 11,
#             "lines.linewidth": 2.5,
#             "lines.markersize": 8,
#         }
#     )
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
#     baseline = [1.0] * len(k_values)

#     # ARI
#     ax1.plot(k_values, baseline, "k--", linewidth=2, label="Raw")
#     ax1.plot(k_values, ari_tada, "o-", color="#ff7f0e", label="TA-DA (k,ℓ)")
#     ax1.plot(k_values, ari_tada_t, "s--", color="#1f77b4", label="TA-DA (k,ℓ,t)")
#     ax1.set_xlabel("k")
#     ax1.set_ylabel("ARI")
#     ax1.set_ylim(0, 1.05)
#     ax1.legend()
#     ax1.grid(True, linestyle="--", alpha=0.3)

#     # NMI
#     ax2.plot(k_values, baseline, "k--", linewidth=2, label="Raw")
#     ax2.plot(k_values, nmi_tada, "o-", color="#ff7f0e", label="TA-DA (k,ℓ)")
#     ax2.plot(k_values, nmi_tada_t, "s--", color="#1f77b4", label="TA-DA (k,ℓ,t)")
#     ax2.set_xlabel("k")
#     ax2.set_ylabel("NMI")
#     ax2.set_ylim(0, 1.05)
#     ax2.legend()
#     ax2.grid(True, linestyle="--", alpha=0.3)

#     fig.suptitle(f"{dataset_name} — ℓ={ell}, t={t_value}", fontsize=12)
#     plt.tight_layout()
#     plt.show()


# # =====================================================================
# # 9) MAIN
# # =====================================================================


# def run_tada_t_pipeline():
#     file_path = "./Train.csv"
#     df = pd.read_csv(file_path, sep=",")

#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive_col = "Spending_Score"
#     contextual_attrs = ["Var_1"]
#     label = "Segmentation"

#     df.dropna(subset=qids + [sensitive_col] + [label], inplace=True)

#     # Combine all non-sensitive features (QIDs + contextual + label)
#     categorical_cols = [
#         c for c in qids + contextual_attrs + [label] if df[c].dtype == "object"
#     ]

#     k_values = [2, 5, 10, 15, 20, 25, 50]
#     ell, t_value = 3, 0.2
#     dataset_name = "Marketing"
#     n_partitions, n_runs = 3, 3

#     print("=" * 70)
#     print("TA-DA + t-closeness CLUSTERING PIPELINE")
#     print("=" * 70)
#     print(f"Dataset: {dataset_name}  |  Sensitive: {sensitive_col}")
#     print(f"k-values: {k_values}  |  ℓ={ell}  |  t={t_value}\n")

#     X_raw, sensitive_raw = preprocess_data(
#         df[qids + contextual_attrs + [sensitive_col] + [label]],
#         sensitive_col,
#         categorical_cols,
#     )

#     ari_tada, nmi_tada, ari_tada_t, nmi_tada_t = evaluate_tada_and_tada_t(
#         X_raw,
#         sensitive_raw,
#         k_values,
#         ell,
#         t_value,
#         n_partitions,
#         n_downstream_clusters=5,
#         n_runs=n_runs,
#     )

#     print("\n" + "=" * 70)
#     print("RESULTS SUMMARY (mean over runs)")
#     print("=" * 70)
#     print(f"{'k':>5} | {'TA-DA (k,ℓ)':>12} | {'TA-DA (k,ℓ,t)':>14}")
#     print("-" * 70)
#     for i, k in enumerate(k_values):
#         print(
#             f"{k:>5} | ARI={ari_tada[i]:.3f}/{nmi_tada[i]:.3f} | "
#             f"ARI={ari_tada_t[i]:.3f}/{nmi_tada_t[i]:.3f}"
#         )

#     plot_results(
#         k_values, ari_tada, nmi_tada, ari_tada_t, nmi_tada_t, ell, t_value, dataset_name
#     )

#     print("\nPipeline complete — TA-DA (k,ℓ,t) comparison ready.")


# if __name__ == "__main__":
#     run_tada_t_pipeline()


"""
TA_DA (Target-Aware Data Anonymization) for Clustering
Final version with:
 - Pairwise t-closeness enforcement
 - Average EMD logging
 - Δ-utility plot (percent change in ARI/NMI)
Dataset: Marketing (Train.csv)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


# =====================================================================
# 1) PREPROCESSING
# =====================================================================


def preprocess_data(df, sensitive_col, categorical_cols):
    df = df.copy()
    sensitive_raw = df[sensitive_col].values
    df_features = df.drop(columns=[sensitive_col])

    for col in categorical_cols:
        if col in df_features.columns:
            le = LabelEncoder()
            df_features[col] = le.fit_transform(df_features[col].astype(str))

    df_features = df_features.apply(pd.to_numeric)
    X_raw = StandardScaler().fit_transform(df_features)
    return X_raw, sensitive_raw


# =====================================================================
# 2) INITIAL CLUSTERING
# =====================================================================


def initial_clustering(X, k, random_state=42):
    n_clusters = max(1, X.shape[0] // (2 * k))
    km = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300
    )
    return km.fit_predict(X), km.cluster_centers_


# =====================================================================
# 3) (k, ℓ)-COMPLIANCE MERGING
# =====================================================================


def kl_postprocessing(X, labels, sensitive, k, ell):
    clusters = {}
    for i, lbl in enumerate(labels):
        clusters.setdefault(lbl, []).append(i)
    centroids = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}

    while True:
        viol = [
            cid
            for cid, idxs in clusters.items()
            if len(idxs) < k or len(set(sensitive[idxs])) < ell
        ]
        if not viol:
            break
        cid = viol[0]
        cA = centroids[cid]
        best, mind = None, float("inf")
        for other in clusters:
            if other == cid:
                continue
            d = np.linalg.norm(cA - centroids[other])
            if d < mind:
                best, mind = other, d
        clusters[best].extend(clusters[cid])
        del clusters[cid]
        centroids[best] = X[clusters[best]].mean(axis=0)
    return clusters


# =====================================================================
# 4) IMPROVED t-CLOSENESS ENFORCEMENT
# =====================================================================


def emd_distance(d1, d2):
    cdf1, cdf2 = np.cumsum(d1), np.cumsum(d2)
    return np.sum(np.abs(cdf1 - cdf2)) / len(d1)


def enforce_t_closeness(X, sensitive, clusters, t):
    """
    Pairwise t-closeness enforcement: merge only the most violating cluster
    with its nearest centroid until all satisfy EMD ≤ t.
    Returns updated clusters and average EMD value.
    """
    gdist = pd.Series(sensitive).value_counts(normalize=True).sort_index()
    cents = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}

    while True:
        viol = []
        for cid, idxs in clusters.items():
            ldist = (
                pd.Series(sensitive[idxs])
                .value_counts(normalize=True)
                .reindex(gdist.index, fill_value=0)
            )
            emd = emd_distance(ldist.values, gdist.values)
            if emd > t:
                viol.append((cid, emd))
        if not viol:
            break
        viol.sort(key=lambda x: x[1], reverse=True)
        cid, _ = viol[0]
        cA = cents[cid]
        best, mind = None, float("inf")
        for other in clusters:
            if other == cid:
                continue
            d = np.linalg.norm(cA - cents[other])
            if d < mind:
                best, mind = other, d
        clusters[best].extend(clusters[cid])
        del clusters[cid]
        cents[best] = X[clusters[best]].mean(axis=0)
        del cents[cid]

    # compute average EMD
    emd_vals = []
    for idxs in clusters.values():
        ldist = (
            pd.Series(sensitive[idxs])
            .value_counts(normalize=True)
            .reindex(gdist.index, fill_value=0)
        )
        emd_vals.append(emd_distance(ldist.values, gdist.values))
    avg_emd = np.mean(emd_vals)
    return clusters, avg_emd


# =====================================================================
# 5) ANONYMIZE WITH CENTROIDS
# =====================================================================


def anonymize_with_centroids(X, clusters):
    X_a = X.copy()
    for idxs in clusters.values():
        X_a[idxs] = X[idxs].mean(axis=0)
    return X_a


# =====================================================================
# 6) PARTITION DATASET
# =====================================================================


def partition_dataset(X, sensitive, n_parts, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(X))
    size = len(X) // n_parts
    parts = []
    for i in range(n_parts):
        s, e = i * size, (i + 1) * size if i < n_parts - 1 else len(X)
        ids = idx[s:e]
        parts.append((X[ids], sensitive[ids], ids))
    return parts


# =====================================================================
# 7) EVALUATION
# =====================================================================


def evaluate(X_raw, sens, k_vals, ell, t, n_parts=3, n_clusters=5, n_runs=3, seed0=42):
    ari_tada, nmi_tada, ari_tada_t, nmi_tada_t = [], [], [], []
    emd_logs = []

    for run in range(n_runs):
        seed = seed0 + run
        print(f"\n{'='*70}\nRun {run+1}/{n_runs} (seed={seed})\n{'='*70}")
        base = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        raw_labels = base.fit_predict(X_raw)
        parts = partition_dataset(X_raw, sens, n_parts, seed)

        a_t, n_t, a_tt, n_tt, e_t = [], [], [], [], []
        for k in k_vals:
            print(f"\nk={k}:")
            X_tada_full = np.zeros_like(X_raw)
            X_tada_t_full = np.zeros_like(X_raw)
            emd_vals = []

            for Xp, sp, ids in parts:
                lab, _ = initial_clustering(Xp, k, seed)
                c_kl = kl_postprocessing(Xp, lab, sp, k, ell)
                X_tada_full[ids] = anonymize_with_centroids(Xp, c_kl)
                c_t, avg_emd = enforce_t_closeness(Xp, sp, c_kl.copy(), t)
                X_tada_t_full[ids] = anonymize_with_centroids(Xp, c_t)
                emd_vals.append(avg_emd)

            # downstream clustering
            km1 = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            km2 = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            l1, l2 = km1.fit_predict(X_tada_full), km2.fit_predict(X_tada_t_full)
            a1, n1 = adjusted_rand_score(raw_labels, l1), normalized_mutual_info_score(
                raw_labels, l1
            )
            a2, n2 = adjusted_rand_score(raw_labels, l2), normalized_mutual_info_score(
                raw_labels, l2
            )
            print(
                f"TA-DA: ARI={a1:.4f}, NMI={n1:.4f} | +t-closeness: ARI={a2:.4f}, NMI={n2:.4f} | avg EMD={np.mean(emd_vals):.4f}"
            )

            a_t.append(a1)
            n_t.append(n1)
            a_tt.append(a2)
            n_tt.append(n2)
            e_t.append(np.mean(emd_vals))
        ari_tada.append(a_t)
        nmi_tada.append(n_t)
        ari_tada_t.append(a_tt)
        nmi_tada_t.append(n_tt)
        emd_logs.append(e_t)

    return (
        np.mean(ari_tada, 0),
        np.mean(nmi_tada, 0),
        np.mean(ari_tada_t, 0),
        np.mean(nmi_tada_t, 0),
        np.mean(emd_logs, 0),
    )


# =====================================================================
# 8) PLOTTING
# =====================================================================


def plot_all(k_vals, ari1, nmi1, ari2, nmi2, emd, ell, t, name):
    plt.figure(figsize=(12, 5))
    base = [1.0] * len(k_vals)

    plt.subplot(1, 2, 1)
    plt.plot(k_vals, base, "k--", label="Raw")
    plt.plot(k_vals, ari1, "o-", color="orange", label="TA-DA (k,ℓ)")
    plt.plot(k_vals, ari2, "s--", color="royalblue", label="TA-DA (k,ℓ,t)")
    plt.xlabel("k")
    plt.ylabel("ARI")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, ls="--", alpha=0.3)
    plt.title("ARI Comparison")

    plt.subplot(1, 2, 2)
    plt.plot(k_vals, base, "k--", label="Raw")
    plt.plot(k_vals, nmi1, "o-", color="orange", label="TA-DA (k,ℓ)")
    plt.plot(k_vals, nmi2, "s--", color="royalblue", label="TA-DA (k,ℓ,t)")
    plt.xlabel("k")
    plt.ylabel("NMI")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, ls="--", alpha=0.3)
    plt.title("NMI Comparison")

    plt.suptitle(f"{name} — ℓ={ell}, t={t}", fontsize=12)
    plt.tight_layout()
    plt.show()

    # Δ-utility plot
    dA = 100 * (np.array(ari2) - np.array(ari1)) / (np.array(ari1) + 1e-10)
    dN = 100 * (np.array(nmi2) - np.array(nmi1)) / (np.array(nmi1) + 1e-10)
    plt.figure(figsize=(8, 4))
    plt.plot(k_vals, dA, "o-", color="darkorange", label="Δ ARI (%)")
    plt.plot(k_vals, dN, "s--", color="royalblue", label="Δ NMI (%)")
    plt.axhline(0, color="k", ls="--", lw=1)
    plt.title("Utility Change after Applying t-closeness")
    plt.xlabel("k")
    plt.ylabel("% change")
    plt.grid(True, ls="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Average EMD plot
    plt.figure(figsize=(6, 4))
    plt.plot(k_vals, emd, "o-", color="green")
    plt.title("Average EMD per k (after t-closeness)")
    plt.xlabel("k")
    plt.ylabel("EMD")
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


# =====================================================================
# 9) MAIN
# =====================================================================


def run_pipeline():
    df = pd.read_csv("./Train.csv", sep=",")
    qids = [
        "ID",
        "Gender",
        "Ever_Married",
        "Age",
        "Graduated",
        "Profession",
        "Work_Experience",
        "Family_Size",
    ]
    sens = "Spending_Score"
    ctx = ["Var_1"]
    label = "Segmentation"
    df.dropna(subset=qids + [sens] + [label], inplace=True)
    cat_cols = [c for c in qids + ctx + [label] if df[c].dtype == "object"]

    k_vals = [2, 5, 10, 15, 20, 25, 50]
    ell, t = 3, 0.2
    name = "Marketing"
    parts, runs = 3, 3

    print("=" * 70)
    print("TA-DA + t-closeness CLUSTERING PIPELINE (Final)")
    print("=" * 70)

    X, S = preprocess_data(df[qids + ctx + [sens] + [label]], sens, cat_cols)
    ari1, nmi1, ari2, nmi2, emd = evaluate(X, S, k_vals, ell, t, parts, 5, runs)

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (mean over runs)")
    print("=" * 70)
    print(f"{'k':>5} | {'TA-DA (k,ℓ)':>15} | {'TA-DA (k,ℓ,t)':>17} | {'avg EMD':>8}")
    print("-" * 75)
    for i, k in enumerate(k_vals):
        print(
            f"{k:>5} | ARI={ari1[i]:.3f}/{nmi1[i]:.3f} | "
            f"ARI={ari2[i]:.3f}/{nmi2[i]:.3f} | {emd[i]:>8.4f}"
        )

    plot_all(k_vals, ari1, nmi1, ari2, nmi2, emd, ell, t, name)
    print("\nPipeline complete — validated t-closeness and Δ-utility plots ready.")


if __name__ == "__main__":
    run_pipeline()

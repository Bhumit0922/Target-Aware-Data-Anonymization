"""
TA_DA: Target-Aware Data Anonymization (Clustering) with (k, ℓ, t)-compliance
Dataset: Marketing (Train.csv)
Implements TA-DA (k,ℓ) and TA-DA (k,ℓ,t) with visualization.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")


# ======================================================================
# 1) PREPROCESSING
# ======================================================================


def preprocess_data(df: pd.DataFrame, sensitive_col: str, categorical_cols: List[str]):
    df = df.copy()
    sensitive_raw = df[sensitive_col].values
    df_features = df.drop(columns=[sensitive_col])

    label_encoders = {}
    for col in categorical_cols:
        if col in df_features.columns:
            le = LabelEncoder()
            df_features[col] = le.fit_transform(df_features[col].astype(str))
            label_encoders[col] = le

    df_features = df_features.apply(pd.to_numeric)
    X_raw = StandardScaler().fit_transform(df_features)
    return X_raw, sensitive_raw


# ======================================================================
# 2) INITIAL CLUSTERING
# ======================================================================


def initial_clustering(X: np.ndarray, k: int, random_state: int = 42):
    n_samples = X.shape[0]
    n_clusters = max(1, n_samples // (2 * k))
    km = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300
    )
    labels = km.fit_predict(X)
    centroids = km.cluster_centers_
    return labels, centroids


# ======================================================================
# 3) (k, ℓ, t)-COMPLIANCE MERGING
# ======================================================================


def compute_distribution(vals: np.ndarray) -> Dict:
    unique, counts = np.unique(vals, return_counts=True)
    total = len(vals)
    return {v: c / total for v, c in zip(unique, counts)}


def compute_l1_distance(d1: Dict, d2: Dict) -> float:
    all_vals = set(d1.keys()) | set(d2.keys())
    return sum(abs(d1.get(v, 0.0) - d2.get(v, 0.0)) for v in all_vals)


def check_t_closeness(vals: np.ndarray, global_dist: Dict, t: float) -> bool:
    if t >= 999:
        return True
    d = compute_distribution(vals)
    return compute_l1_distance(d, global_dist) <= t


def klt_postprocessing(X, labels, sensitive, k, ell, t=999.0):
    clusters = {}
    for i, lbl in enumerate(labels):
        clusters.setdefault(lbl, []).append(i)

    centroids = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}
    global_dist = compute_distribution(sensitive)

    for _ in range(len(X)):
        violating = []
        for cid, idxs in clusters.items():
            if (
                len(idxs) < k
                or len(set(sensitive[idxs])) < ell
                or not check_t_closeness(sensitive[idxs], global_dist, t)
            ):
                violating.append(cid)
        if not violating:
            break

        cid = violating[0]
        cA = centroids[cid]
        best, min_dist = None, float("inf")
        for other in clusters:
            if other == cid:
                continue
            d = np.linalg.norm(cA - centroids[other])
            if d < min_dist:
                min_dist, best = d, other
        if best is None:
            break

        clusters[best].extend(clusters[cid])
        del clusters[cid]
        centroids[best] = X[clusters[best]].mean(axis=0)
        if cid in centroids:
            del centroids[cid]

    # compute avg EMD
    emd = np.mean(
        [
            compute_l1_distance(compute_distribution(sensitive[idxs]), global_dist)
            for idxs in clusters.values()
        ]
    )
    return clusters, emd


# ======================================================================
# 4) ANONYMIZATION
# ======================================================================


def anonymize_with_centroids(X, clusters):
    X_an = X.copy()
    for cid, idxs in clusters.items():
        X_an[idxs] = X[idxs].mean(axis=0)
    return X_an


# ======================================================================
# 5) DATA PARTITION (simulate multiple data controllers)
# ======================================================================


def partition_dataset(X, sensitive, n_parts, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(X))
    size = len(X) // n_parts
    parts = []
    for i in range(n_parts):
        start = i * size
        end = (i + 1) * size if i < n_parts - 1 else len(X)
        ids = idx[start:end]
        parts.append((X[ids], sensitive[ids], ids))
    return parts


# ======================================================================
# 6) EVALUATION: TA-DA (k,ℓ) vs TA-DA (k,ℓ,t)
# ======================================================================


def evaluate_tada(
    X_raw,
    sensitive,
    k_values,
    ell,
    t_value,
    n_parts=3,
    n_clusters=5,
    n_runs=3,
    seed_base=42,
):
    ari_tada, nmi_tada, ari_tada_t, nmi_tada_t, emd_all = [], [], [], [], []

    for run in range(n_runs):
        seed = seed_base + run
        print(f"\n{'='*70}\nRun {run+1}/{n_runs} (seed={seed})\n{'='*70}")

        base = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        raw_labels = base.fit_predict(X_raw)
        parts = partition_dataset(X_raw, sensitive, n_parts, seed)

        run_ari_tada, run_nmi_tada, run_ari_tada_t, run_nmi_tada_t, run_emd = (
            [],
            [],
            [],
            [],
            [],
        )

        for k in k_values:
            print(f"\nk={k}:")
            X_tada_all = np.zeros_like(X_raw)
            X_tada_t_all = np.zeros_like(X_raw)
            emds_k = []

            for Xp, sp, ids in parts:
                labels, _ = initial_clustering(Xp, k, seed)
                c_kl, _ = klt_postprocessing(Xp, labels, sp, k, ell, t=999.0)
                c_klt, emd_val = klt_postprocessing(Xp, labels, sp, k, ell, t=t_value)
                emds_k.append(emd_val)
                X_tada_all[ids] = anonymize_with_centroids(Xp, c_kl)
                X_tada_t_all[ids] = anonymize_with_centroids(Xp, c_klt)

            # downstream clustering
            km1 = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            km2 = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            l1, l2 = km1.fit_predict(X_tada_all), km2.fit_predict(X_tada_t_all)

            a1, n1 = adjusted_rand_score(raw_labels, l1), normalized_mutual_info_score(
                raw_labels, l1
            )
            a2, n2 = adjusted_rand_score(raw_labels, l2), normalized_mutual_info_score(
                raw_labels, l2
            )
            print(
                f"TA-DA (k,ℓ): ARI={a1:.4f}, NMI={n1:.4f} | +t-closeness: ARI={a2:.4f}, NMI={n2:.4f} | avg EMD={np.mean(emds_k):.4f}"
            )

            run_ari_tada.append(a1)
            run_nmi_tada.append(n1)
            run_ari_tada_t.append(a2)
            run_nmi_tada_t.append(n2)
            run_emd.append(np.mean(emds_k))

        ari_tada.append(run_ari_tada)
        nmi_tada.append(run_nmi_tada)
        ari_tada_t.append(run_ari_tada_t)
        nmi_tada_t.append(run_nmi_tada_t)
        emd_all.append(run_emd)

    return (
        np.mean(ari_tada, axis=0),
        np.mean(nmi_tada, axis=0),
        np.mean(ari_tada_t, axis=0),
        np.mean(nmi_tada_t, axis=0),
        np.mean(emd_all, axis=0),
    )


# ======================================================================
# 7) PLOTTING
# ======================================================================


def plot_results(
    k_values,
    ari_tada,
    nmi_tada,
    ari_tada_t,
    nmi_tada_t,
    emd,
    ell,
    t_value,
    dataset_name,
):
    plt.figure(figsize=(12, 5))
    base = [1.0] * len(k_values)

    plt.subplot(1, 2, 1)
    plt.plot(k_values, base, "k--", label="Raw")
    plt.plot(k_values, ari_tada, "o-", color="orange", label="TA-DA (k,ℓ)")
    plt.plot(k_values, ari_tada_t, "s--", color="green", label="TA-DA (k,ℓ,t)")
    plt.xlabel("k")
    plt.ylabel("ARI")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, ls="--", alpha=0.4)
    plt.title("ARI Comparison")

    plt.subplot(1, 2, 2)
    plt.plot(k_values, base, "k--", label="Raw")
    plt.plot(k_values, nmi_tada, "o-", color="orange", label="TA-DA (k,ℓ)")
    plt.plot(k_values, nmi_tada_t, "s--", color="green", label="TA-DA (k,ℓ,t)")
    plt.xlabel("k")
    plt.ylabel("NMI")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, ls="--", alpha=0.4)
    plt.title("NMI Comparison")

    plt.suptitle(f"{dataset_name} — ℓ={ell}, t={t_value}", fontsize=12)
    plt.tight_layout()
    plt.show()

    # Plot average EMD
    plt.figure(figsize=(6, 4))
    plt.plot(k_values, emd, "o-", color="blue")
    plt.title("Average EMD per k (after t-closeness)")
    plt.xlabel("k")
    plt.ylabel("EMD")
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


# ======================================================================
# 8) MAIN PIPELINE
# ======================================================================


def run_tada_pipeline():
    csv_path = "./Train.csv"
    sensitive_col = "Spending_Score"
    categorical_cols = [
        "ID",
        "Gender",
        "Ever_Married",
        "Age",
        "Graduated",
        "Profession",
        "Work_Experience",
        "Family_Size",
        "Var_1",
        "Segmentation",
    ]
    k_values = [2, 5, 10, 15, 20, 25, 50]
    ell, t_value = 3, 0.2
    dataset_name = "Marketing"
    n_parts, n_runs = 3, 3

    print("=" * 70)
    print("TA-DA (k,ℓ) vs TA-DA (k,ℓ,t) — Marketing Dataset")
    print("=" * 70)

    df = pd.read_csv(csv_path, sep=",")
    X, S = preprocess_data(df, sensitive_col, categorical_cols)

    ari1, nmi1, ari2, nmi2, emd = evaluate_tada(
        X, S, k_values, ell, t_value, n_parts, 5, n_runs
    )

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (mean over runs)")
    print("=" * 70)
    print(f"{'k':>5} | {'TA-DA (k,ℓ)':>15} | {'TA-DA (k,ℓ,t)':>17} | {'avg EMD':>8}")
    print("-" * 70)
    for i, k in enumerate(k_values):
        print(
            f"{k:>5} | ARI={ari1[i]:.3f}/{nmi1[i]:.3f} | ARI={ari2[i]:.3f}/{nmi2[i]:.3f} | {emd[i]:>8.4f}"
        )

    plot_results(k_values, ari1, nmi1, ari2, nmi2, emd, ell, t_value, dataset_name)
    print("\nPipeline complete — TA-DA (k,ℓ) vs (k,ℓ,t) comparison ready.")


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run_tada_pipeline()

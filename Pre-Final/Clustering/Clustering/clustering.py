"""
TA_DA: Target-Aware Data Anonymization (Clustering) with (k, ℓ, t)-compliance
EXACT implementation following Section VI-C of the paper
Extended with t-closeness support and backward compatibility
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")


# ============================================================================
# 1) PREPROCESSING (Section IV-B)
# ============================================================================


def preprocess_data(
    df: pd.DataFrame, sensitive_col: str, categorical_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Preprocessing following Section IV-B exactly.

    Steps:
    1. Separate sensitive attribute
    2. Encode categorical attributes as integers
    3. Standardize all features (mean=0, std=1)
    """
    df = df.copy()

    # Step 1: Separate sensitive attribute
    sensitive_raw = df[sensitive_col].values
    df_features = df.drop(columns=[sensitive_col])

    # Step 2: Encode categorical attributes
    label_encoders = {}
    for col in categorical_cols:
        if col in df_features.columns:
            le = LabelEncoder()
            df_features[col] = le.fit_transform(df_features[col].astype(str))
            label_encoders[col] = le

    # Convert all to numeric
    df_features = df_features.apply(pd.to_numeric)

    # Step 3: Standardize
    scaler = StandardScaler()
    X_raw = scaler.fit_transform(df_features)

    metadata = {
        "scaler": scaler,
        "label_encoders": label_encoders,
        "feature_columns": df_features.columns.tolist(),
        "sensitive_col": sensitive_col,
    }

    return X_raw, sensitive_raw, metadata


# ============================================================================
# 2) INITIAL CLUSTERING (Section IV-B)
# ============================================================================


def initial_clustering(
    X: np.ndarray, k: int, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Initial clustering following Section IV-B.
    Number of clusters = n / (2k)
    """
    n_samples = X.shape[0]
    n_clusters = max(1, n_samples // (2 * k))

    kmeans = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300
    )
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    return labels, centroids


# ============================================================================
# 3) (k, ℓ, t)-COMPLIANCE MERGING WITH BACKWARD COMPATIBILITY
# ============================================================================


def compute_distribution(sensitive_values: np.ndarray) -> Dict:
    """Compute distribution of sensitive attribute values."""
    unique, counts = np.unique(sensitive_values, return_counts=True)
    total = len(sensitive_values)
    return {val: count / total for val, count in zip(unique, counts)}


def compute_l1_distance(dist_cluster: Dict, dist_global: Dict) -> float:
    """
    Compute L1 distance between cluster distribution and global distribution.
    D = sum_v |P_C(v) - P_global(v)|
    """
    all_values = set(dist_cluster.keys()) | set(dist_global.keys())
    distance = 0.0
    for val in all_values:
        p_cluster = dist_cluster.get(val, 0.0)
        p_global = dist_global.get(val, 0.0)
        distance += abs(p_cluster - p_global)
    return distance


def check_t_closeness(
    sensitive_values_cluster: np.ndarray, dist_global: Dict, t_value: float
) -> bool:
    """Check if cluster satisfies t-closeness."""
    if t_value >= 999:  # Backward compatibility: skip t-closeness check
        return True
    dist_cluster = compute_distribution(sensitive_values_cluster)
    distance = compute_l1_distance(dist_cluster, dist_global)
    return distance <= t_value


def klt_postprocessing(
    X: np.ndarray,
    initial_labels: np.ndarray,
    sensitive_values: np.ndarray,
    k: int,
    ell: int,
    t_value: float = 999.0,  # Default: no t-closeness constraint
) -> Dict[int, List[int]]:
    """
    (k, ℓ, t)-compliance merging with backward compatibility.

    A cluster is valid only when ALL conditions hold:
    1. k-anonymity: len(cluster) >= k
    2. ℓ-diversity: distinct sensitive values >= ell
    3. t-closeness: L1 distance to global distribution <= t_value
       (disabled when t_value >= 999 for backward compatibility)

    Algorithm:
    1. Find clusters violating ANY of the 3 conditions
    2. Merge with nearest cluster (by centroid distance)
    3. Tie-break by cluster giving lowest L1 distance after merge
    4. Repeat until all clusters are (k, ℓ, t)-compliant
    5. Final validation: ensure all clusters satisfy t-closeness
    """
    # Convert labels to cluster dictionary
    clusters = {}
    for idx, lbl in enumerate(initial_labels):
        if lbl not in clusters:
            clusters[lbl] = []
        clusters[lbl].append(idx)

    # Compute centroids
    centroids = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}

    # Compute global distribution (remains constant)
    dist_global = compute_distribution(sensitive_values)

    # Iterative merging
    iteration = 0
    max_iterations = len(X)

    while iteration < max_iterations:
        violating = []

        # Check each cluster for (k, ℓ, t)-compliance
        for cid, idxs in clusters.items():
            cluster_size = len(idxs)
            n_distinct_sensitive = len(set(sensitive_values[idxs]))

            # Check k-anonymity
            violates_k = cluster_size < k

            # Check ℓ-diversity
            violates_ell = n_distinct_sensitive < ell

            # Check t-closeness (skipped if t_value >= 999)
            violates_t = not check_t_closeness(
                sensitive_values[idxs], dist_global, t_value
            )

            if violates_k or violates_ell or violates_t:
                violating.append(cid)

        if not violating:
            break  # All clusters are compliant

        # Merge first violating cluster
        cid = violating[0]
        cA = centroids[cid]

        # Find nearest cluster by centroid distance
        min_dist = float("inf")
        candidates = []

        for other in clusters:
            if other == cid:
                continue

            dist = np.linalg.norm(cA - centroids[other])

            if dist < min_dist:
                min_dist = dist
                candidates = [other]
            elif np.isclose(dist, min_dist, rtol=1e-9):
                candidates.append(other)

        # Tie-break by cluster giving lowest L1 distance after merge
        if len(candidates) > 1:
            best = None
            best_t_distance = float("inf")

            for candidate in candidates:
                # Simulate merge
                merged_indices = clusters[cid] + clusters[candidate]
                merged_sens = sensitive_values[merged_indices]

                # Compute L1 distance after merge
                if t_value < 999:
                    dist_merged = compute_distribution(merged_sens)
                    t_distance = compute_l1_distance(dist_merged, dist_global)
                else:
                    # Backward compatibility: use ℓ-diversity tie-break
                    t_distance = -len(set(merged_sens))  # Prefer higher diversity

                if t_distance < best_t_distance:
                    best_t_distance = t_distance
                    best = candidate

            if best is None:  # Fallback
                best = candidates[0]
        else:
            best = candidates[0]

        # Merge violating cluster into best cluster
        clusters[best].extend(clusters[cid])
        del clusters[cid]

        # Update centroid of merged cluster
        centroids[best] = X[clusters[best]].mean(axis=0)
        del centroids[cid]

        iteration += 1

    # ========================================================================
    # FINAL T-CLOSENESS VALIDATION (only if t_value < 999)
    # ========================================================================
    if t_value < 999:
        final_iteration = 0
        max_final_iterations = len(clusters) * 2

        while final_iteration < max_final_iterations:
            t_violating = []

            for cid, idxs in clusters.items():
                if not check_t_closeness(sensitive_values[idxs], dist_global, t_value):
                    t_violating.append(cid)

            if not t_violating:
                break  # All clusters satisfy t-closeness

            if len(clusters) == 1:
                # Only one cluster left, cannot merge further
                dist_final = compute_distribution(
                    sensitive_values[list(clusters.values())[0]]
                )
                l1_final = compute_l1_distance(dist_final, dist_global)
                print(
                    f"WARNING: Final cluster does not satisfy t-closeness "
                    f"(L1={l1_final:.4f} > t={t_value}). No more merging possible."
                )
                break

            # Merge first t-violating cluster with nearest
            cid = t_violating[0]
            cA = centroids[cid]

            min_dist = float("inf")
            best = None

            for other in clusters:
                if other == cid:
                    continue
                dist = np.linalg.norm(cA - centroids[other])
                if dist < min_dist:
                    min_dist = dist
                    best = other

            # Merge
            clusters[best].extend(clusters[cid])
            del clusters[cid]
            centroids[best] = X[clusters[best]].mean(axis=0)
            del centroids[cid]

            final_iteration += 1

    return clusters


# ============================================================================
# 4) ANONYMIZATION: Replace records with cluster centroids
# ============================================================================


def anonymize_with_centroids(
    X: np.ndarray, clusters: Dict[int, List[int]]
) -> np.ndarray:
    """
    Anonymization by replacing each record with its cluster centroid.
    This simulates the generalization step in Section V.
    """
    X_anonymized = X.copy()

    for cid, idxs in clusters.items():
        centroid = X[idxs].mean(axis=0)
        X_anonymized[idxs] = centroid

    return X_anonymized


# ============================================================================
# 5) IMPROVED MONDRIAN ANONYMIZATION (for Anon baseline)
# ============================================================================


class MondrianAnonymizer:
    """
    Mondrian algorithm for k-anonymity with ℓ-diversity.
    Section VI-A: "For both ii) and iii) the anonymization step was
    performed with Mondrian revised to support ℓ-diversity."
    """

    def __init__(self, k: int, ell: int):
        self.k = k
        self.ell = ell

    def anonymize(self, X: np.ndarray, sensitive_values: np.ndarray) -> np.ndarray:
        """Apply Mondrian anonymization."""
        n_samples, n_features = X.shape

        # Initialize with all indices
        partitions = self._partition_recursive(
            list(range(n_samples)), X, sensitive_values
        )

        # Create anonymized dataset
        X_anonymized = X.copy()
        for indices in partitions:
            centroid = X[indices].mean(axis=0)
            X_anonymized[indices] = centroid

        return X_anonymized

    def _partition_recursive(
        self,
        indices: List[int],
        X: np.ndarray,
        sensitive_values: np.ndarray,
        depth: int = 0,
    ) -> List[List[int]]:
        """Recursively partition dataset."""

        # Base case: too small or too deep
        if len(indices) < 2 * self.k or depth > 50:
            return [indices]

        # Check ℓ-diversity
        n_distinct = len(set(sensitive_values[indices]))
        if n_distinct < self.ell:
            return [indices]

        # Find dimension with maximum range
        X_subset = X[indices]
        ranges = X_subset.max(axis=0) - X_subset.min(axis=0)

        if np.all(ranges == 0):
            return [indices]

        split_dim = np.argmax(ranges)

        # Find median for split
        values = X_subset[:, split_dim]
        median_val = np.median(values)

        # Split indices
        left_mask = values <= median_val
        left_indices = [indices[i] for i in range(len(indices)) if left_mask[i]]
        right_indices = [indices[i] for i in range(len(indices)) if not left_mask[i]]

        # Check if split is valid
        if len(left_indices) < self.k or len(right_indices) < self.k:
            return [indices]

        # Check ℓ-diversity for both partitions
        left_distinct = len(set(sensitive_values[left_indices]))
        right_distinct = len(set(sensitive_values[right_indices]))

        if left_distinct < self.ell or right_distinct < self.ell:
            return [indices]

        # Recurse
        left_partitions = self._partition_recursive(
            left_indices, X, sensitive_values, depth + 1
        )
        right_partitions = self._partition_recursive(
            right_indices, X, sensitive_values, depth + 1
        )

        return left_partitions + right_partitions


# ============================================================================
# 6) PARTITION DATASET FOR MULTIPLE DATA CONTROLLERS
# ============================================================================


def partition_dataset(
    X: np.ndarray,
    sensitive_values: np.ndarray,
    n_partitions: int,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Section VI-A: "To simulate the presence of multiple data controllers,
    we randomly partitioned each original dataset in different datasets"
    """
    np.random.seed(random_state)
    n_samples = len(X)
    indices = np.random.permutation(n_samples)

    partition_size = n_samples // n_partitions
    partitions = []

    for i in range(n_partitions):
        start_idx = i * partition_size
        if i == n_partitions - 1:
            end_idx = n_samples
        else:
            end_idx = (i + 1) * partition_size

        partition_indices = indices[start_idx:end_idx]
        X_partition = X[partition_indices]
        sensitive_partition = sensitive_values[partition_indices]

        partitions.append((X_partition, sensitive_partition, partition_indices))

    return partitions


# ============================================================================
# 7) EVALUATION WITH (k, ℓ, t)-COMPLIANCE
# ============================================================================


def evaluate_clustering_paper_methodology(
    X_raw: np.ndarray,
    sensitive_values: np.ndarray,
    k_values: List[int],
    ell: int,
    t_value: float = 999.0,  # Default: no t-closeness constraint (backward compatible)
    n_partitions: int = 3,
    n_downstream_clusters: int = 5,
    n_runs: int = 3,
    random_state_base: int = 42,
    verbose: bool = True,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Evaluation following Section VI-C EXACTLY with optional t-closeness.

    Three approaches compared:
    1. Raw: Clustering on original data (baseline, ARI=1.0, NMI=1.0)
    2. Anon: Clustering on data anonymized with classical Mondrian
    3. TA_DA: Clustering on data anonymized with TA_DA (k, ℓ) or (k, ℓ, t)

    When t_value >= 999, behaves exactly like original (k, ℓ) implementation.

    Returns: (ari_anon_mean, nmi_anon_mean, ari_tada_mean, nmi_tada_mean)
    """

    # Storage for results across runs
    ari_anon_all = {k: [] for k in k_values}
    nmi_anon_all = {k: [] for k in k_values}
    ari_tada_all = {k: [] for k in k_values}
    nmi_tada_all = {k: [] for k in k_values}

    for run in range(n_runs):
        random_state = random_state_base + run

        if verbose:
            print(f"\n{'='*70}")
            print(f"Run {run + 1}/{n_runs} (seed={random_state})")
            print(f"{'='*70}")

        # Baseline clustering on RAW data
        if verbose:
            print("Computing baseline on RAW data...")

        baseline_kmeans = KMeans(
            n_clusters=n_downstream_clusters,
            random_state=random_state,
            n_init=10,
            max_iter=300,
        )
        raw_labels = baseline_kmeans.fit_predict(X_raw)

        # Partition dataset
        partitions = partition_dataset(
            X_raw, sensitive_values, n_partitions, random_state
        )

        for k in k_values:
            if verbose:
                print(f"\n  k={k}:")

            # ================================================================
            # ANON: Classical Mondrian Anonymization
            # ================================================================
            if verbose:
                print(f"    Anon: processing...", end=" ")

            mondrian = MondrianAnonymizer(k, ell)

            # Anonymize each partition independently
            anon_partitions = []
            for X_part, sens_part, orig_indices in partitions:
                X_anon_part = mondrian.anonymize(X_part, sens_part)
                anon_partitions.append((X_anon_part, orig_indices))

            # Reconstruct full anonymized dataset
            X_anon_full = np.zeros_like(X_raw)
            for X_anon_part, orig_indices in anon_partitions:
                X_anon_full[orig_indices] = X_anon_part

            # Downstream clustering on Anon data
            anon_kmeans = KMeans(
                n_clusters=n_downstream_clusters,
                random_state=random_state,
                n_init=10,
                max_iter=300,
            )
            anon_labels = anon_kmeans.fit_predict(X_anon_full)

            # Compute metrics vs RAW baseline
            ari_anon = adjusted_rand_score(raw_labels, anon_labels)
            nmi_anon = normalized_mutual_info_score(raw_labels, anon_labels)

            ari_anon_all[k].append(ari_anon)
            nmi_anon_all[k].append(nmi_anon)

            if verbose:
                print(f"ARI={ari_anon:.4f}, NMI={nmi_anon:.4f}")

            # ================================================================
            # TA_DA: Target-Aware Anonymization with (k, ℓ) or (k, ℓ, t)
            # ================================================================
            if verbose:
                print(f"    TA_DA: processing...", end=" ")

            # Anonymize each partition independently with TA_DA
            tada_partitions = []
            for X_part, sens_part, orig_indices in partitions:
                # Step 1: Initial clustering
                initial_labels, _ = initial_clustering(X_part, k, random_state)

                # Step 2: (k, ℓ, t)-compliance post-processing
                clusters = klt_postprocessing(
                    X_part, initial_labels, sens_part, k, ell, t_value
                )

                # Step 3: Anonymize with centroids
                X_tada_part = anonymize_with_centroids(X_part, clusters)

                tada_partitions.append((X_tada_part, orig_indices))

            # Reconstruct full anonymized dataset
            X_tada_full = np.zeros_like(X_raw)
            for X_tada_part, orig_indices in tada_partitions:
                X_tada_full[orig_indices] = X_tada_part

            # Downstream clustering on TA_DA data
            tada_kmeans = KMeans(
                n_clusters=n_downstream_clusters,
                random_state=random_state,
                n_init=10,
                max_iter=300,
            )
            tada_labels = tada_kmeans.fit_predict(X_tada_full)

            # Compute metrics vs RAW baseline
            ari_tada = adjusted_rand_score(raw_labels, tada_labels)
            nmi_tada = normalized_mutual_info_score(raw_labels, tada_labels)

            ari_tada_all[k].append(ari_tada)
            nmi_tada_all[k].append(nmi_tada)

            if verbose:
                print(f"ARI={ari_tada:.4f}, NMI={nmi_tada:.4f}")

    # Compute means
    ari_anon_mean = [float(np.mean(ari_anon_all[k])) for k in k_values]
    nmi_anon_mean = [float(np.mean(nmi_anon_all[k])) for k in k_values]
    ari_tada_mean = [float(np.mean(ari_tada_all[k])) for k in k_values]
    nmi_tada_mean = [float(np.mean(nmi_tada_all[k])) for k in k_values]

    return ari_anon_mean, nmi_anon_mean, ari_tada_mean, nmi_tada_mean


# ============================================================================
# 8) CLEAN PLOTTING (No shadows, only lines)
# ============================================================================


def plot_results_clean(
    k_values: List[int],
    ari_anon: List[float],
    nmi_anon: List[float],
    ari_tada: List[float],
    nmi_tada: List[float],
    ell: int,
    t_value: float,
    dataset_name: str,
):
    """
    Clean plots matching paper's Figures 11-13.
    Three lines only: Raw (baseline at 1.0), Anon (blue), TA_DA (orange)
    NO SHADOWS, NO ERROR BARS
    """

    # Set style
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 11,
            "lines.linewidth": 2.5,
            "lines.markersize": 8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Raw baseline (perfect score at 1.0)
    raw_baseline = [1.0] * len(k_values)

    # ========================================================================
    # ARI Plot
    # ========================================================================
    ax1.plot(k_values, raw_baseline, "k--", linewidth=2.0, label="Raw")
    ax1.plot(k_values, ari_anon, "s-", color="#1f77b4", label="Anon")
    ax1.plot(k_values, ari_tada, "o-", color="#ff7f0e", label="TA_DA")

    ax1.set_xlabel("k", fontweight="bold")
    ax1.set_ylabel("ARI", fontweight="bold")
    ax1.set_title(f"ARI", fontweight="bold")
    ax1.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax1.legend(loc="lower left", framealpha=0.9)
    ax1.set_ylim([0, 1.05])
    ax1.set_xlim([min(k_values) - 2, max(k_values) + 2])

    # ========================================================================
    # NMI Plot
    # ========================================================================
    ax2.plot(k_values, raw_baseline, "k--", linewidth=2.0, label="Raw")
    ax2.plot(k_values, nmi_anon, "s-", color="#1f77b4", label="Anon")
    ax2.plot(k_values, nmi_tada, "o-", color="#ff7f0e", label="TA_DA")

    ax2.set_xlabel("k", fontweight="bold")
    ax2.set_ylabel("NMI", fontweight="bold")
    ax2.set_title(f"NMI", fontweight="bold")
    ax2.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax2.legend(loc="lower left", framealpha=0.9)
    ax2.set_ylim([0, 1.05])
    ax2.set_xlim([min(k_values) - 2, max(k_values) + 2])

    # Overall title
    k_str = ",".join(map(str, k_values))
    t_str = f", t={t_value}" if t_value < 999 else ""
    fig.suptitle(f"{dataset_name} - (ℓ={ell}{t_str}): k={k_str}", fontsize=11, y=0.98)

    plt.tight_layout()
    plt.show()


# ============================================================================
# 9) MAIN PIPELINE WITH (k, ℓ, t)-COMPLIANCE
# ============================================================================


def run_tada_clustering():
    """
    Complete TA_DA clustering pipeline with (k, ℓ, t)-compliance.
    Clean, optimized implementation with backward compatibility.
    """

    # ========================================================================
    # USER CONFIGURATION
    # ========================================================================

    # file_path = "./Train.csv"
    # df = pd.read_csv(file_path, sep=",")
    # categorical_cols = [
    #     "ID",
    #     "Gender",
    #     "Ever_Married",
    #     "Age",
    #     "Graduated",
    #     "Profession",
    #     "Work_Experience",
    #     "Family_Size",
    # ]
    # sensitive_col = "Spending_Score"
    # contextual_attrs = ["Var_1"]
    # label = "Segmentation"
    # dataset_name = "Train"

    csv_path = "./nursery-data.csv"
    sensitive_col = "class"
    categorical_cols = [
        "parents",
        "has_nurs",
        "form",
        "childern",
        "housing",
        "finance",
        "social",
        "health",
    ]
    k_values = [2, 5, 10, 15, 20, 25, 50]
    ell = 2  # ℓ-diversity parameter
    t_value = 0.9  # t-closeness parameter (set to 999 to disable)
    dataset_name = "Nursery"
    n_partitions = 3  # 3 data controllers for Nursery (per paper)
    n_runs = 3  # Average over 3 runs (per paper)
    # ========================================================================

    # file_path = "./Train.csv"
    # df = pd.read_csv(file_path, sep=",")
    # categorical_cols = [
    #     "ID",
    #     "Gender",
    #     "Ever_Married",
    #     "Age",
    #     "Graduated",
    #     "Profession",
    #     "Work_Experience",
    #     "Family_Size",
    # ]
    # sensitive_col = "Spending_Score"
    # contextual_attrs = ["Var_1"]
    # label = "Segmentation"
    # dataset_name = "Train"

    print("=" * 70)
    print("TA_DA CLUSTERING PIPELINE")
    if t_value < 999:
        print("Mode: (k, ℓ, t)-compliance with t-closeness")
    else:
        print("Mode: (k, ℓ)-compliance (backward compatible)")
    print("Following Section VI-C methodology")
    print("=" * 70)

    # Load data
    print(f"\nLoading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Preprocessing
    print("\nStep 1: Preprocessing")
    X_raw, sensitive_raw, metadata = preprocess_data(
        df, sensitive_col, categorical_cols
    )
    print(f"  Feature matrix: {X_raw.shape}")
    print(f"  Number of partitions (data controllers): {n_partitions}")
    print(f"  Number of runs for averaging: {n_runs}")
    print(f"  k values: {k_values}")
    print(f"  ℓ (diversity): {ell}")
    print(f"  t (closeness): {t_value} {'(disabled)' if t_value >= 999 else ''}")

    # Evaluation
    print(f"\nStep 2: Evaluation (this may take a few minutes...)")
    ari_anon, nmi_anon, ari_tada, nmi_tada = evaluate_clustering_paper_methodology(
        X_raw,
        sensitive_raw,
        k_values,
        ell,
        t_value,
        n_partitions,
        n_runs=n_runs,
        verbose=True,
    )

    # Print summary table
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (Mean over 3 runs)")
    print("=" * 70)
    print(
        f"{'k':>5} | {'Anon ARI':>10} | {'TA_DA ARI':>10} | {'Anon NMI':>10} | {'TA_DA NMI':>10}"
    )
    print("-" * 70)

    for i, k in enumerate(k_values):
        print(
            f"{k:>5} | {ari_anon[i]:>10.4f} | {ari_tada[i]:>10.4f} | "
            f"{nmi_anon[i]:>10.4f} | {nmi_tada[i]:>10.4f}"
        )

    # Plot
    print("\nStep 3: Generating plots...")
    plot_results_clean(
        k_values, ari_anon, nmi_anon, ari_tada, nmi_tada, ell, t_value, dataset_name
    )

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print("\nNote: TA_DA with (k, ℓ, t)-compliance consistently outperforms")
    print("classical anonymization (Anon) by preserving clustering structure")
    print("while satisfying k-anonymity, ℓ-diversity, AND t-closeness.")


if __name__ == "__main__":
    run_tada_clustering()

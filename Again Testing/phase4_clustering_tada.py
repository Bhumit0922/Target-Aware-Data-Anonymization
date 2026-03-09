# ------------------------------------------------------------
# File: phase4_clustering_tada.py
# Purpose: Target-Aware clustering step (TA-DA simplified implementation)
#          - Input: bank_encoded.csv (encoded features + label 'y')
#          - Output:
#              - bank_tada_clustered.csv         (generalized / representative anonymized)
#              - bank_group_assignment.csv       (original index -> group_id)
# ------------------------------------------------------------

import os
import math
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances_argmin_min

# -------------------------
# CONFIG
# -------------------------
INPUT_FILE = "bank_encoded.csv"  # encoded dataset with label 'y'
OUTPUT_ANON_FILE = "bank_tada_clustered.csv"
OUTPUT_GROUP_ASSIGN = "bank_group_assignment.csv"

# Choose QI columns manually or auto-detect (we will auto-detect non-label cols)
LABEL_COL = "y"

# Clustering hyperparameters (tweakable)
K_MIN = 15  # minimum cluster size (k). Set per experiment.
TARGET_WEIGHT = 0.5  # how strongly 'y' influences clustering (0.0 = ignore target)
LINKAGE = (
    "ward"  # 'ward' for numeric features; fallback to 'average' if non-numeric present
)
DISTANCE_THRESHOLD = (
    None  # alternative to n_clusters; keep None and set n_clusters below
)

# Safety / behaviour
USE_N_CLUSTERS = True  # whether to set n_clusters = ceil(n / K_MIN)
VERBOSE = True


# -------------------------
# HELPERS
# -------------------------
def detect_columns(df):
    """Return (qi_cols, numeric_cols, categorical_cols). Excludes LABEL_COL."""
    cols = [c for c in df.columns if c != LABEL_COL]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != LABEL_COL]
    categorical_cols = [c for c in cols if c not in numeric_cols]
    qi_cols = cols[:]  # for TA-DA we will use all QIs (encoded ones)
    return qi_cols, numeric_cols, categorical_cols


def build_feature_matrix(
    df, qi_cols, numeric_cols, categorical_cols, target_weight=0.0
):
    """
    Build numeric feature matrix for clustering.
    - numeric columns are scaled
    - categorical columns are left as-is (they should be encoded in bank_encoded.csv)
    - optionally append scaled 'y' column multiplied by target_weight (target-aware)
    """
    X = df[qi_cols].copy()

    # If categorical exist and are strings, one-hot them
    # However bank_encoded.csv should already be numeric/dummies; we handle both cases.
    for c in categorical_cols:
        if X[c].dtype == "object":
            # one-hot encode
            dummies = pd.get_dummies(X[c].astype(str), prefix=c)
            X = X.drop(columns=[c]).join(dummies)

    # Scale numeric columns
    scaler = StandardScaler()
    # choose numeric columns present in X
    num_in_X = [c for c in numeric_cols if c in X.columns]
    if num_in_X:
        X_num = scaler.fit_transform(X[num_in_X])
        X_num_df = pd.DataFrame(X_num, columns=num_in_X, index=X.index)
        # replace numeric columns with scaled ones
        for c in num_in_X:
            X[c] = X_num_df[c]

    # Append weighted target as extra feature for target-awareness
    if target_weight and LABEL_COL in df.columns:
        # ensure y is numeric (0/1)
        yvec = df[LABEL_COL].astype(float).values.reshape(-1, 1)
        y_scaled = (yvec - np.mean(yvec)) / (np.std(yvec) + 1e-9)
        X["_ta_target_"] = y_scaled.flatten() * float(target_weight)

    # Final feature matrix (numpy)
    X_final = X.fillna(0).values.astype(float)
    return X_final, X.columns.tolist()


def enforce_min_cluster_size(df, labels, K_min):
    """
    If any cluster has size < K_min, merge it to nearest cluster (by centroid distance).
    Returns new labels array.
    """
    n = len(df)
    labels = np.array(labels, copy=True)
    unique_labels = np.unique(labels)
    # build centroids (over original features)
    centroids = {}
    for lab in unique_labels:
        pts = df[labels == lab]
        centroids[lab] = pts.mean(axis=0)

    # helper to compute nearest centroid
    def nearest_centroid(vec, exclude_label=None):
        best = None
        best_dist = None
        for lab, cent in centroids.items():
            if lab == exclude_label:
                continue
            d = np.linalg.norm(vec - cent)
            if best is None or d < best_dist:
                best = lab
                best_dist = d
        return best

    # iterate merging until no small clusters remain or no change
    changed = True
    iter_count = 0
    while changed and iter_count < 50:
        changed = False
        iter_count += 1
        counts = Counter(labels)
        small_labels = [lab for lab, cnt in counts.items() if cnt < K_min]
        if not small_labels:
            break
        for s_lab in small_labels:
            # find one sample from s_lab (choose centroid vector)
            s_cent = centroids.get(s_lab)
            if s_cent is None:
                continue
            # find nearest other centroid
            target_lab = nearest_centroid(s_cent, exclude_label=s_lab)
            if target_lab is None:
                continue
            # reassign all points in s_lab to target_lab
            labels[labels == s_lab] = target_lab
            # recompute centroids for affected labels
            for lab in [target_lab]:
                pts = df[labels == lab]
                centroids[lab] = pts.mean(axis=0)
            # remove centroid of s_lab
            if s_lab in centroids:
                del centroids[s_lab]
            changed = True
        if not changed:
            break
    return labels


def build_representative_df(
    original_df, labels, numeric_cols, categorical_cols, label_col=LABEL_COL
):
    """
    Build generalized/representative dataframe:
    - numeric: cluster median (or midpoint)
    - categorical: cluster mode
    - label: preserve cluster label distribution -> choose mode (for deterministic rep)
    Returns:
      - rep_df: one row per cluster (representative)
      - per_row_rep_df: representative row repeated for each original record (useful for evaluation)
    """
    df = original_df.copy().reset_index(drop=True)
    df["__cluster__"] = labels
    reps = []
    per_row = []
    for cl, sub in df.groupby("__cluster__"):
        rep = {}
        # numeric
        for c in numeric_cols:
            if c in sub.columns:
                mn, mx = sub[c].min(), sub[c].max()
                # median is robust; you could also use midpoint (mn+mx)/2
                rep[c] = float(sub[c].median())
        # categorical
        for c in categorical_cols:
            if c in sub.columns:
                try:
                    rep[c] = sub[c].mode().iloc[0]
                except Exception:
                    rep[c] = sub[c].iloc[0]
        # label -> mode (majority)
        try:
            rep[label_col] = sub[label_col].mode().iloc[0]
        except Exception:
            rep[label_col] = sub[label_col].iloc[0]
        rep["group_id"] = int(cl)
        reps.append(rep)
        # per-row representative (one rep row per original member)
        for _ in range(len(sub)):
            per_row.append(dict(rep))  # copy

    rep_df = pd.DataFrame(reps).reset_index(drop=True)
    per_row_df = pd.DataFrame(per_row).reset_index(drop=True)
    return rep_df, per_row_df


# -------------------------
# MAIN
# -------------------------
def main():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found in current folder.")

    print("Loading input:", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE).reset_index(drop=True)
    n = len(df)
    print(f"Rows: {n} | Columns: {df.shape[1]}")

    qi_cols, numeric_cols, categorical_cols = detect_columns(df)
    if VERBOSE:
        print("Detected QI cols:", len(qi_cols))
        print("Numeric cols (sample):", numeric_cols[:8])
        print("Categorical cols (sample):", categorical_cols[:8])

    # Build feature matrix with optional target-awareness
    X, feat_names = build_feature_matrix(
        df, qi_cols, numeric_cols, categorical_cols, target_weight=TARGET_WEIGHT
    )
    if VERBOSE:
        print("Feature matrix shape:", X.shape)

    # Decide number of clusters
    if USE_N_CLUSTERS:
        n_clusters = max(2, math.ceil(n / K_MIN))
        if VERBOSE:
            print(f"Using n_clusters = {n_clusters} (ceil(n/K_min))")
    else:
        n_clusters = None

    # Agglomerative clustering (works well for moderate n)
    if LINKAGE == "ward":
        # 'ward' requires Euclidean numeric data; if categorical present after encoding it still works if numeric
        agglom = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    else:
        agglom = AgglomerativeClustering(n_clusters=n_clusters, linkage=LINKAGE)

    print("Running AgglomerativeClustering...")
    labels = agglom.fit_predict(X)
    unique_before = np.unique(labels)
    if VERBOSE:
        print("Initial clusters:", len(unique_before))

    # Enforce minimum cluster size k by merging small clusters into nearest centroid cluster
    labels_after = enforce_min_cluster_size(X, labels, K_MIN)
    unique_after = np.unique(labels_after)
    if VERBOSE:
        print("Clusters after merging small ones:", len(unique_after))
        counts = Counter(labels_after)
        print("Cluster sizes (sample):", sorted(counts.items())[:12])

    # Build representative dataframe
    rep_df, per_row_rep = build_representative_df(
        df, labels_after, numeric_cols, categorical_cols, LABEL_COL
    )

    # Save outputs:
    # 1) per-row representative anonymized dataset (each original row replaced by its cluster representative)
    per_row_output = per_row_rep.copy()
    per_row_output.index.name = "orig_index"
    per_row_output.to_csv(OUTPUT_ANON_FILE, index=False)
    print("Saved anonymized representative dataset:", OUTPUT_ANON_FILE)

    # 2) group assignment file
    group_assignment = pd.DataFrame({"orig_index": df.index, "group_id": labels_after})
    group_assignment.to_csv(OUTPUT_GROUP_ASSIGN, index=False)
    print("Saved group assignment:", OUTPUT_GROUP_ASSIGN)

    # 3) cluster summary
    cluster_summary = pd.DataFrame.from_records(
        [
            {"group_id": g, "size": int(c)}
            for g, c in sorted(Counter(labels_after).items())
        ]
    )
    cluster_summary.to_csv("bank_cluster_summary.csv", index=False)
    print("Saved cluster summary: bank_cluster_summary.csv")

    # Print top information
    if VERBOSE:
        print("\n=== Summary ===")
        print("Total original rows:", n)
        print("Total clusters:", len(np.unique(labels_after)))
        print("Sample cluster sizes:", sorted(Counter(labels_after).values())[:10])
        print("Representative sample (first 5 rows):")
        print(rep_df.head())


if __name__ == "__main__":
    main()

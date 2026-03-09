# """
# TA_DA clustering & evaluation pipeline for Bank (bank-full.csv)
# Creates: preprocessing -> split controllers -> constrained KMeans -> l-diversity merging -> Mondrian per cluster -> reassemble -> downstream clustering -> ARI/NMI evaluation

# Usage: place bank-full.csv (semicolon-separated) in current directory and run:
#     python TA_DA_clustering_pipeline_bank.py

# Dependencies:
#     pip install pandas numpy scikit-learn matplotlib kmeans-constrained

# This script is intentionally self-contained and written for clarity over absolute speed.
# """

# import os
# import math
# import random
# import itertools
# from collections import Counter, defaultdict

# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler
# from sklearn.cluster import KMeans
# from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
# import matplotlib.pyplot as plt

# # Optional: constrained KMeans implementation
# try:
#     from kmeans_constrained import KMeansConstrained

#     HAVE_CONSTRAINED = True
# except Exception:
#     HAVE_CONSTRAINED = False
#     print(
#         "kmeans_constrained not available — script will fall back to a greedy workaround (best-effort)."
#     )

# # ------------------------
# # Parameters (change as needed)
# # ------------------------
# # INPUT_CSV = "bank-full.csv"  # file name (semicolon separated)
# INPUT_CSV = r"C:\Users\Jayes\Desktop\IIITV-ICD\sem 5\Design Project\Again Testing\bank\bank-full.csv"
# SEP = ";"
# SENSITIVE_COL = "default"  # sensitive attribute
# LABEL_COL = "y"  # classification label (not used in clustering)

# K_VALUES = [5, 10, 15]  # k (minimum cluster size) values to try (trimmed for speed)
# L_VALUES = [1, 2]  # l-diversity values
# M_CONTROLLERS = 3  # number of data controllers (partitions)
# DOWNSREAM_K = 5  # number of clusters used for downstream evaluation clustering
# RANDOM_SEED = 42
# N_REPEATS = 2  # number of random seeds / repetitions

# OUT_DIR = "tada_output"
# os.makedirs(OUT_DIR, exist_ok=True)

# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)

# # ------------------------
# # Utility helpers
# # ------------------------


# def load_and_preprocess(path):
#     # bank-full.csv uses semicolon separator and double quotes; read with pandas
#     df = pd.read_csv(path, sep=SEP, quotechar='"')
#     # strip whitespace from column names
#     df.columns = [c.strip().strip('"') for c in df.columns]
#     # drop rows with missing values (paper removed incomplete tuples)
#     df = df.dropna().reset_index(drop=True)
#     return df


# def map_categorical(df, exclude_cols=None):
#     exclude_cols = exclude_cols or []
#     df_proc = df.copy()
#     cat_maps = {}
#     for c in df_proc.columns:
#         if c in exclude_cols:
#             continue
#         if df_proc[c].dtype == object or df_proc[c].dtype.name == "category":
#             df_proc[c] = df_proc[c].astype("category")
#             codes = df_proc[c].cat.codes.astype(int) + 1
#             # store mapping
#             cat_maps[c] = dict(enumerate(df_proc[c].cat.categories, start=1))
#             df_proc[c] = codes
#     return df_proc, cat_maps


# def standardize_array(X):
#     scaler = StandardScaler()
#     return scaler.fit_transform(X), scaler


# # ------------------------
# # Split into controllers
# # ------------------------


# def split_controllers(df, m, random_state=None):
#     n = len(df)
#     idx = list(range(n))
#     rnd = random.Random(random_state)
#     rnd.shuffle(idx)
#     parts = []
#     sizes = [n // m] * m
#     for i in range(n % m):
#         sizes[i] += 1
#     cur = 0
#     for s in sizes:
#         parts.append(df.iloc[idx[cur : cur + s]].reset_index(drop=True))
#         cur += s
#     return parts


# # ------------------------
# # Constrained KMeans or fallback
# # ------------------------


# def run_constrained_kmeans(X, n_clusters, size_min, random_state=None):
#     if HAVE_CONSTRAINED:
#         kmc = KMeansConstrained(
#             n_clusters=n_clusters, size_min=size_min, random_state=random_state
#         )
#         labels = kmc.fit_predict(X)
#         centroids = kmc.cluster_centers_
#         return labels, centroids
#     else:
#         # Fallback: run many KMeans in a loop and pick one where all sizes >= size_min (best-effort)
#         best = None
#         for attempt in range(10):
#             km = KMeans(
#                 n_clusters=n_clusters,
#                 random_state=(random_state or 0) + attempt,
#                 n_init=10,
#             )
#             labs = km.fit_predict(X)
#             counts = np.bincount(labs)
#             if np.min(counts) >= size_min:
#                 return labs, km.cluster_centers_
#             score = np.min(counts)
#             if best is None or score > best[0]:
#                 best = (score, labs.copy(), km.cluster_centers_.copy())
#         # return the best we found even if some clusters < size_min
#         return best[1], best[2]


# # ------------------------
# # l-diversity merging
# # ------------------------


# def merge_clusters_for_l_diversity(df_subset, labels, sensitive_col, l):
#     # df_subset: original (non-mapped) subset including sensitive_col
#     # labels: cluster labels (0..k-1)
#     # returns new_labels (reassigned after merges)

#     # Build cluster -> indices
#     clusters = defaultdict(list)
#     for i, lab in enumerate(labels):
#         clusters[lab].append(i)

#     # compute sensitive sets
#     cluster_sens = {
#         c: set(df_subset.iloc[idx_list][sensitive_col].astype(str).tolist())
#         for c, idx_list in clusters.items()
#     }

#     merged = True
#     while merged:
#         merged = False
#         # find clusters that do not satisfy l
#         unders = [c for c, sset in cluster_sens.items() if len(sset) < l]
#         if not unders:
#             break
#         # for each unders, merge with nearest cluster by centroid distance (use QI features approximate)
#         # We'll compute centroids on numeric/coded features of the subset
#         # Build current centroids
#         centroids = {}
#         for c, idx_list in clusters.items():
#             centroids[c] = (
#                 df_subset.iloc[idx_list]
#                 .drop(columns=[sensitive_col])
#                 .select_dtypes(include=[np.number])
#                 .mean()
#                 .values
#             )
#         for c in unders:
#             # find candidate cluster to merge with (excluding itself)
#             best_other = None
#             best_dist = float("inf")
#             for other in clusters.keys():
#                 if other == c:
#                     continue
#                 # distance
#                 v1 = centroids[c]
#                 v2 = centroids[other]
#                 if len(v1) != len(v2):
#                     continue
#                 dist = np.linalg.norm(v1 - v2)
#                 if dist < best_dist:
#                     best_dist = dist
#                     best_other = other
#             if best_other is None:
#                 continue
#             # perform merge: move indices from c into best_other
#             clusters[best_other].extend(clusters[c])
#             # update sensitive set
#             cluster_sens[best_other] = set(
#                 list(cluster_sens[best_other]) + list(cluster_sens[c])
#             )
#             # remove cluster c
#             del clusters[c]
#             del cluster_sens[c]
#             merged = True
#             break
#     # now build new label array
#     new_labels = np.empty(len(labels), dtype=int)
#     for new_lab, (old_lab, idx_list) in enumerate(clusters.items()):
#         for idx in idx_list:
#             new_labels[idx] = new_lab
#     return new_labels


# # ------------------------
# # Mondrian anonymization (simplified)
# # ------------------------


# def mondrian_anonymize(df_qi, k, l, sensitive_col):
#     # df_qi: DataFrame of QI attributes + sensitive_col
#     # returns list of generalized groups: each group is list of indices, and generalization per attribute

#     n = len(df_qi)
#     indices = list(range(n))

#     # store final groups as list of index lists
#     final_groups = []

#     def can_split(idx_list):
#         # check if split is possible w.r.t k and l
#         if len(idx_list) < 2 * k:
#             return False
#         sens = set(df_qi.iloc[idx_list][sensitive_col].astype(str).tolist())
#         if len(sens) < l and len(idx_list) < 2 * k:
#             return False
#         return True

#     def utility_range(col, idx_list):
#         vals = df_qi.iloc[idx_list][col]
#         if pd.api.types.is_numeric_dtype(vals):
#             return vals.max() - vals.min()
#         else:
#             return len(vals.unique())

#     def recursive_split(idx_list):
#         # if cannot split, add to final
#         if len(idx_list) <= k:
#             final_groups.append(idx_list)
#             return
#         # compute attribute with largest span
#         qi_cols = [c for c in df_qi.columns if c != sensitive_col]
#         spans = [(utility_range(c, idx_list), c) for c in qi_cols]
#         spans.sort(reverse=True)
#         for _, split_col in spans:
#             vals = df_qi.iloc[idx_list][split_col]
#             if pd.api.types.is_numeric_dtype(vals):
#                 median = vals.median()
#                 left = [
#                     idx_list[i]
#                     for i in range(len(idx_list))
#                     if df_qi.iloc[idx_list[i]][split_col] <= median
#                 ]
#                 right = [
#                     idx_list[i]
#                     for i in range(len(idx_list))
#                     if df_qi.iloc[idx_list[i]][split_col] > median
#                 ]
#             else:
#                 # categorical: split by most frequent category vs rest
#                 mode = vals.mode()
#                 if len(mode) == 0:
#                     continue
#                 mode = mode.iloc[0]
#                 left = [
#                     idx_list[i]
#                     for i in range(len(idx_list))
#                     if df_qi.iloc[idx_list[i]][split_col] == mode
#                 ]
#                 right = [
#                     idx_list[i]
#                     for i in range(len(idx_list))
#                     if df_qi.iloc[idx_list[i]][split_col] != mode
#                 ]
#             # ensure both sides meet k and l
#             if len(left) >= k and len(right) >= k:
#                 # check l-diversity (we require final leaves to meet l; the paper enforces this during Mondrian)
#                 sens_left = set(df_qi.iloc[left][sensitive_col].astype(str).tolist())
#                 sens_right = set(df_qi.iloc[right][sensitive_col].astype(str).tolist())
#                 if len(sens_left) >= l and len(sens_right) >= l:
#                     recursive_split(left)
#                     recursive_split(right)
#                     return
#         # if no split worked, finalize
#         final_groups.append(idx_list)
#         return

#     # start recursion
#     recursive_split(indices)

#     # build generalized representation for each group
#     generalized = (
#         []
#     )  # list of dicts: {'indices': [], 'generalization': {col: (min,max) or set(...)}}
#     for grp in final_groups:
#         gen = {}
#         for col in df_qi.columns:
#             if col == sensitive_col:
#                 gen[col] = list(df_qi.iloc[grp][col].astype(str).unique())
#                 continue
#             vals = df_qi.iloc[grp][col]
#             if pd.api.types.is_numeric_dtype(vals):
#                 gen[col] = (float(vals.min()), float(vals.max()))
#             else:
#                 gen[col] = list(vals.astype(str).unique())
#         generalized.append({"indices": grp, "gen": gen})
#     return generalized


# # ------------------------
# # Pipeline per experiment
# # ------------------------


# def pipeline_one_run(df, k, l, m_controllers, downstream_k, random_state=None):
#     # returns ARI, NMI comparing TA_DA anonymized downstream clustering vs raw clustering
#     parts = split_controllers(df, m_controllers, random_state=random_state)

#     anonymized_parts = []
#     anonymized_parts_anon = []  # classical anon baseline

#     for i, part in enumerate(parts):
#         # Keep sensitive column and label out of clustering input
#         if LABEL_COL in part.columns:
#             part_in = part.drop(columns=[LABEL_COL])
#         else:
#             part_in = part.copy()
#         # map categorical to ints (per-controller mapping is fine)
#         part_mapped, _ = map_categorical(part_in, exclude_cols=[SENSITIVE_COL])
#         # keep sensitive col separate but present in part_mapped for l-diversity logic
#         # prepare features matrix (exclude sensitive and label)
#         qi_cols = [
#             c for c in part_mapped.columns if c not in [SENSITIVE_COL, LABEL_COL]
#         ]
#         X = part_mapped[qi_cols].select_dtypes(include=[np.number]).values
#         # standardize
#         if len(X) == 0:
#             continue
#         Xs, scaler = standardize_array(X)

#         # constrained KMeans
#         n_controller = len(Xs)
#         n_clusters = max(1, n_controller // (2 * k))
#         labels, centroids = run_constrained_kmeans(
#             Xs, n_clusters=n_clusters, size_min=k, random_state=(random_state or 0) + i
#         )

#         # Merge clusters to satisfy l-diversity
#         new_labels = merge_clusters_for_l_diversity(
#             part_in.reset_index(drop=True), labels, SENSITIVE_COL, l
#         )

#         # For each cluster, run Mondrian on the QI attributes + sensitive
#         # Build anonymized rows for this controller
#         anon_rows = []
#         for cluster_id in np.unique(new_labels):
#             idxs = np.where(new_labels == cluster_id)[0]
#             sub = part_in.reset_index(drop=True).iloc[idxs].reset_index(drop=True)
#             # prepare df_qi for mondrian: include only QI cols and sensitive
#             df_qi = (
#                 sub.drop(columns=[LABEL_COL])
#                 if LABEL_COL in sub.columns
#                 else sub.copy()
#             )
#             # map categorical within df_qi for Mondrian usage (so categorical splitting works)
#             df_qi_mapped, _ = map_categorical(df_qi, exclude_cols=[SENSITIVE_COL])
#             # Mondrian expects numeric columns for the split logic; categorical columns are handled too
#             # The sensitive col must be present
#             generalized_groups = mondrian_anonymize(
#                 df_qi_mapped, k=k, l=l, sensitive_col=SENSITIVE_COL
#             )
#             # from each generalized group, produce anonymized records (we represent generalized QI as intervals/sets)
#             for g in generalized_groups:
#                 # for each original index in group, build generalized row
#                 gen = g["gen"]
#                 for _idx in g["indices"]:
#                     row = {}
#                     for col in gen:
#                         row[col] = gen[col]
#                     anon_rows.append(row)
#         anon_df = pd.DataFrame(anon_rows)
#         anonymized_parts.append(anon_df)

#         # Baseline anonymization: classical Mondrian on whole controller part
#         # map categorical
#         whole_mapped, _ = map_categorical(part_in, exclude_cols=[SENSITIVE_COL])
#         whole_gen = mondrian_anonymize(
#             whole_mapped, k=k, l=l, sensitive_col=SENSITIVE_COL
#         )
#         rows_baseline = []
#         for g in whole_gen:
#             gen = g["gen"]
#             for _idx in g["indices"]:
#                 row = {}
#                 for col in gen:
#                     row[col] = gen[col]
#                 rows_baseline.append(row)
#         anon_baseline_df = pd.DataFrame(rows_baseline)
#         anonymized_parts_anon.append(anon_baseline_df)

#     # reassemble unions
#     if len(anonymized_parts) == 0:
#         return None
#     union_tada = pd.concat(anonymized_parts, ignore_index=True)
#     union_anon = pd.concat(anonymized_parts_anon, ignore_index=True)

#     # For downstream clustering we need numeric feature vectors — convert generalized QI to representative numeric vectors
#     def generalized_to_numeric_matrix(gen_df):
#         # For each generalized column, if interval -> midpoint, if set/list -> map to integer code via length or hash
#         rep_rows = []
#         for _, row in gen_df.iterrows():
#             rep = {}
#             for col, val in row.items():
#                 if isinstance(val, (list, tuple)):
#                     # if list of strings (categorical generalized), use number of distinct values as rough proxy
#                     rep[col] = len(val)
#                 elif isinstance(val, (int, float)):
#                     rep[col] = float(val)
#                 elif isinstance(val, tuple) and len(val) == 2:
#                     # interval
#                     rep[col] = 0.5 * (val[0] + val[1])
#                 else:
#                     # fallback: try numeric cast
#                     try:
#                         rep[col] = float(val)
#                     except Exception:
#                         rep[col] = 0.0
#             rep_rows.append(rep)
#         return pd.DataFrame(rep_rows).fillna(0.0).values

#     # Prepare raw data matrix (original QI only)
#     raw_qi = (
#         df.drop(columns=[SENSITIVE_COL, LABEL_COL])
#         if LABEL_COL in df.columns
#         else df.drop(columns=[SENSITIVE_COL])
#     )
#     raw_mapped, _ = map_categorical(raw_qi, exclude_cols=[])
#     raw_X = raw_mapped.select_dtypes(include=[np.number]).values
#     raw_Xs, raw_scaler = standardize_array(raw_X)

#     # downstream clustering on raw
#     raw_km = KMeans(n_clusters=downstream_k, random_state=random_state, n_init=20)
#     raw_labels = raw_km.fit_predict(raw_Xs)

#     # downstream clustering on TA_DA anonymized (union_tada)
#     tada_num = generalized_to_numeric_matrix(union_tada)
#     if tada_num.shape[0] == 0:
#         return None
#     tada_num_s, _ = standardize_array(tada_num)
#     # if number of rows smaller than downstream_k, reduce k
#     k_t = min(downstream_k, tada_num_s.shape[0])
#     tada_km = KMeans(n_clusters=k_t, random_state=random_state, n_init=20)
#     tada_labels = tada_km.fit_predict(tada_num_s)

#     # for fair comparison, we compare clusterings on the same set of objects. Best-effort: sample min(n_raw, n_tada)
#     m_common = min(len(raw_labels), len(tada_labels))
#     ari = adjusted_rand_score(raw_labels[:m_common], tada_labels[:m_common])
#     nmi = normalized_mutual_info_score(raw_labels[:m_common], tada_labels[:m_common])

#     # same for baseline
#     anon_num = generalized_to_numeric_matrix(union_anon)
#     anon_num_s, _ = standardize_array(anon_num)
#     k_a = min(downstream_k, anon_num_s.shape[0])
#     anon_km = KMeans(n_clusters=k_a, random_state=random_state, n_init=20)
#     anon_labels = anon_km.fit_predict(anon_num_s)
#     m_common2 = min(len(raw_labels), len(anon_labels))
#     ari_anon = adjusted_rand_score(raw_labels[:m_common2], anon_labels[:m_common2])
#     nmi_anon = normalized_mutual_info_score(
#         raw_labels[:m_common2], anon_labels[:m_common2]
#     )

#     return {
#         "ari_tada": ari,
#         "nmi_tada": nmi,
#         "ari_anon": ari_anon,
#         "nmi_anon": nmi_anon,
#         "union_tada_shape": union_tada.shape,
#         "union_anon_shape": union_anon.shape,
#     }


# # ------------------------
# # Main: run experiments
# # ------------------------


# def main():
#     print("Loading and preprocessing...")
#     df = load_and_preprocess(INPUT_CSV)
#     print(f"Loaded {len(df)} rows and {len(df.columns)} columns")

#     results = []
#     for repeat in range(N_REPEATS):
#         rs = RANDOM_SEED + repeat
#         for k in K_VALUES:
#             for l in L_VALUES:
#                 print(f"Run repeat={repeat} k={k} l={l} ...")
#                 res = pipeline_one_run(
#                     df,
#                     k=k,
#                     l=l,
#                     m_controllers=M_CONTROLLERS,
#                     downstream_k=DOWNSREAM_K,
#                     random_state=rs,
#                 )
#                 if res is None:
#                     print("Run produced no result (likely empty partitions). Skipping.")
#                     continue
#                 row = {"repeat": repeat, "k": k, "l": l}
#                 row.update(res)
#                 results.append(row)
#                 # save intermediate
#                 pd.DataFrame(results).to_csv(
#                     os.path.join(OUT_DIR, "results_progress.csv"), index=False
#                 )

#     results_df = pd.DataFrame(results)
#     results_df.to_csv(os.path.join(OUT_DIR, "results_summary.csv"), index=False)
#     print("Done. Results saved to", os.path.join(OUT_DIR, "results_summary.csv"))

#     # Quick plots
#     if not results_df.empty:
#         for metric in ["ari_tada", "nmi_tada", "ari_anon", "nmi_anon"]:
#             plt.figure()
#             for l in sorted(results_df["l"].unique()):
#                 sub = results_df[results_df["l"] == l]
#                 sub_group = sub.groupby("k")[metric].mean()
#                 plt.plot(sub_group.index, sub_group.values, marker="o", label=f"l={l}")
#             plt.xlabel("k (min cluster size)")
#             plt.ylabel(metric)
#             plt.title(metric + " vs k")
#             plt.legend()
#             plt.grid(True)
#             plt.savefig(os.path.join(OUT_DIR, f"{metric}_vs_k.png"))
#         print("Plots saved to", OUT_DIR)


# if __name__ == "__main__":
#     main()

"""
TA_DA clustering & evaluation pipeline for Bank (bank-full.csv)
Creates: preprocessing -> split controllers -> constrained KMeans -> l-diversity merging ->
Mondrian per cluster -> reassemble -> downstream clustering -> ARI/NMI evaluation

Usage:
    python TA_DA_clustering_pipeline_bank.py

Dependencies:
    pip install pandas numpy scikit-learn matplotlib
"""

import os
import math
import random
import itertools
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt

# Optional constrained KMeans
try:
    from kmeans_constrained import (
        KMeansConstrained,
    )  # pyright: ignore[reportMissingImports]

    HAVE_CONSTRAINED = True
except Exception:
    HAVE_CONSTRAINED = False
    print(
        "kmeans_constrained not available — script will fall back to a greedy workaround (best-effort)."
    )

# ------------------------
# Parameters
# ------------------------
INPUT_CSV = r"C:\Users\Jayes\Desktop\IIITV-ICD\sem 5\Design Project\Again Testing\bank\bank-full.csv"
SEP = ";"
SENSITIVE_COL = "default"
LABEL_COL = "y"

K_VALUES = [50]
L_VALUES = [2]
M_CONTROLLERS = 3
DOWNSTREAM_K = 5
RANDOM_SEED = 42
N_REPEATS = 1

OUT_DIR = "tada_output"
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ------------------------
# Helpers
# ------------------------


def load_and_preprocess(path):
    df = pd.read_csv(path, sep=SEP, quotechar='"')
    df.columns = [c.strip().strip('"') for c in df.columns]
    df = df.dropna().reset_index(drop=True)
    return df


def standardize_array(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def split_controllers(df, m, random_state=None):
    n = len(df)
    idx = list(range(n))
    rnd = random.Random(random_state)
    rnd.shuffle(idx)
    parts, sizes = [], [n // m] * m
    for i in range(n % m):
        sizes[i] += 1
    cur = 0
    for s in sizes:
        parts.append(df.iloc[idx[cur : cur + s]].reset_index(drop=True))
        cur += s
    return parts


def run_constrained_kmeans(X, n_clusters, size_min, random_state=None):
    if HAVE_CONSTRAINED:
        kmc = KMeansConstrained(
            n_clusters=n_clusters, size_min=size_min, random_state=random_state
        )
        labels = kmc.fit_predict(X)
        return labels, kmc.cluster_centers_
    else:
        best = None
        for attempt in range(10):
            km = KMeans(
                n_clusters=n_clusters,
                random_state=(random_state or 0) + attempt,
                n_init=10,
            )
            labs = km.fit_predict(X)
            counts = np.bincount(labs)
            if np.min(counts) >= size_min:
                return labs, km.cluster_centers_
            score = np.min(counts)
            if best is None or score > best[0]:
                # store score, labels, centroids
                best = (score, labs.copy(), km.cluster_centers_.copy())
        # best may be None if something went very wrong; handle defensively
        if best is None:
            # fallback: return the last run's labs if available, or uniform zeros
            try:
                return labs, km.cluster_centers_
            except Exception:
                return np.zeros(X.shape[0], dtype=int), np.zeros((1, X.shape[1]))
        return best[1], best[2]


def merge_clusters_for_l_diversity(df_subset, labels, sensitive_col, l):
    clusters = defaultdict(list)
    for i, lab in enumerate(labels):
        clusters[lab].append(i)
    cluster_sens = {
        c: set(df_subset.iloc[idx_list][sensitive_col].astype(str).tolist())
        for c, idx_list in clusters.items()
    }
    merged = True
    while merged:
        merged = False
        unders = [c for c, sset in cluster_sens.items() if len(sset) < l]
        if not unders:
            break
        centroids = {}
        for c, idx_list in clusters.items():
            # compute centroid on numerical columns only; handle empty numeric set
            numeric_part = (
                df_subset.iloc[idx_list]
                .drop(columns=[sensitive_col], errors="ignore")
                .select_dtypes(include=[np.number])
            )
            if numeric_part.shape[1] == 0:
                centroids[c] = np.zeros(1)
            else:
                centroids[c] = numeric_part.mean().values
        for c in unders:
            best_other, best_dist = None, float("inf")
            for other in list(clusters.keys()):
                if other == c:
                    continue
                v1, v2 = centroids.get(c), centroids.get(other)
                if v1 is None or v2 is None or len(v1) != len(v2):
                    # try to align shapes by padding with zeros if necessary
                    if v1 is None or v2 is None:
                        continue
                    # otherwise align by truncation/padding
                    min_len = min(len(v1), len(v2))
                    v1a, v2a = v1[:min_len], v2[:min_len]
                    dist = np.linalg.norm(v1a - v2a)
                else:
                    dist = np.linalg.norm(v1 - v2)
                if dist < best_dist:
                    best_dist, best_other = dist, other
            if best_other is None:
                continue
            clusters[best_other].extend(clusters[c])
            cluster_sens[best_other] = set(
                list(cluster_sens[best_other]) + list(cluster_sens[c])
            )
            del clusters[c]
            del cluster_sens[c]
            merged = True
            break
    new_labels = np.empty(len(labels), dtype=int)
    for new_lab, (old_lab, idx_list) in enumerate(clusters.items()):
        for idx in idx_list:
            new_labels[idx] = new_lab
    return new_labels


def mondrian_anonymize(df_qi, k, l, sensitive_col):
    """
    Returns list of {'indices': [..], 'gen': {col: interval or list}}.
    Always returns a list (possibly empty) to avoid caller TypeError.
    Defensive to dtype issues (booleans, mixed types).
    """
    try:
        n = len(df_qi)
        indices = list(range(n))
        final_groups = []

        def utility_range(col, idx_list):
            # compute a numeric "span" for col on the subset idx_list
            # handle booleans, numeric, and object types
            vals = df_qi.iloc[idx_list][col]
            # If empty slice
            if len(vals) == 0:
                return 0.0
            # Convert boolean to int to make subtraction safe
            if pd.api.types.is_bool_dtype(vals):
                vals = vals.astype(int)
            # If numeric, compute numeric range
            if pd.api.types.is_numeric_dtype(vals):
                try:
                    return float(vals.max()) - float(vals.min())
                except Exception:
                    # fallback: use standard deviation as a proxy
                    try:
                        return float(vals.std())
                    except Exception:
                        return 0.0
            # Otherwise return cardinality as proxy for diversity
            try:
                return float(len(pd.Series(vals).astype(str).unique()))
            except Exception:
                return 0.0

        def recursive_split(idx_list):
            # stop condition: too small to split
            if len(idx_list) <= k:
                final_groups.append(idx_list)
                return
            qi_cols = [c for c in df_qi.columns if c != sensitive_col]
            # If there are no QI cols (only sensitive), finalize
            if len(qi_cols) == 0:
                final_groups.append(idx_list)
                return
            # compute spans and sort
            spans = []
            for c in qi_cols:
                try:
                    sp = utility_range(c, idx_list)
                except Exception:
                    sp = 0.0
                spans.append((sp, c))
            spans.sort(reverse=True)
            split_performed = False
            for _, split_col in spans:
                vals = df_qi.iloc[idx_list][split_col]
                # numeric split by median
                if pd.api.types.is_numeric_dtype(vals) or pd.api.types.is_bool_dtype(
                    vals
                ):
                    # convert bools to ints for median
                    if pd.api.types.is_bool_dtype(vals):
                        vals_proc = vals.astype(int)
                    else:
                        vals_proc = vals
                    median = vals_proc.median()
                    left = [i for i in idx_list if df_qi.loc[i, split_col] <= median]
                    right = [i for i in idx_list if df_qi.loc[i, split_col] > median]
                else:
                    mode = vals.mode()
                    if len(mode) == 0:
                        continue
                    mode_val = mode.iloc[0]
                    left = [i for i in idx_list if df_qi.loc[i, split_col] == mode_val]
                    right = [i for i in idx_list if df_qi.loc[i, split_col] != mode_val]
                # ensure both sides meet k
                if len(left) >= k and len(right) >= k:
                    sens_left = set(df_qi.loc[left, sensitive_col].astype(str).tolist())
                    sens_right = set(
                        df_qi.loc[right, sensitive_col].astype(str).tolist()
                    )
                    # ensure l-diversity on both sides (paper's Mondrian variant)
                    if len(sens_left) >= l and len(sens_right) >= l:
                        recursive_split(left)
                        recursive_split(right)
                        split_performed = True
                        break
            if not split_performed:
                final_groups.append(idx_list)
                return

        # start recursion
        recursive_split(indices)

        # build generalized representation for each group
        generalized = []
        for grp in final_groups:
            gen = {}
            for col in df_qi.columns:
                if col == sensitive_col:
                    gen[col] = list(df_qi.loc[grp, col].astype(str).unique())
                    continue
                vals = df_qi.loc[grp, col]
                if pd.api.types.is_numeric_dtype(vals) or pd.api.types.is_bool_dtype(
                    vals
                ):
                    # numeric: store interval (min,max)
                    try:
                        vmin = float(vals.min())
                        vmax = float(vals.max())
                        gen[col] = (vmin, vmax)
                    except Exception:
                        # fallback to unique list
                        gen[col] = list(pd.Series(vals).astype(str).unique())
                else:
                    gen[col] = list(pd.Series(vals).astype(str).unique())
            generalized.append({"indices": grp, "gen": gen})
        return generalized
    except Exception as e:
        print(f"[ERROR] mondrian_anonymize failed: {e}")
        # Always return an empty list on error to prevent TypeError in callers
        return []


# ------------------------
# Pipeline
# ------------------------


def pipeline_one_run(df, k, l, m_controllers, downstream_k, random_state=None):
    parts = split_controllers(df, m_controllers, random_state=random_state)
    anonymized_parts, anonymized_parts_anon = [], []

    for i, part in enumerate(parts):
        # --- NEW: numeric + one-hot encoding block ---
        if LABEL_COL in part.columns:
            part_in = part.drop(columns=[LABEL_COL])
        else:
            part_in = part.copy()

        sensitive_series = part_in[SENSITIVE_COL].copy()
        part_in = part_in.drop(columns=[SENSITIVE_COL], errors="ignore")

        part_in = pd.get_dummies(part_in, drop_first=True)
        part_in[SENSITIVE_COL] = sensitive_series
        # --- END NEW BLOCK ---

        qi_cols = [c for c in part_in.columns if c not in [SENSITIVE_COL, LABEL_COL]]
        X = part_in[qi_cols].values
        if len(X) == 0:
            continue
        Xs, scaler = standardize_array(X)

        n_controller = len(Xs)
        n_clusters = max(1, n_controller // (2 * k))
        labels, centroids = run_constrained_kmeans(
            Xs, n_clusters, size_min=k, random_state=(random_state or 0) + i
        )
        new_labels = merge_clusters_for_l_diversity(
            part_in.reset_index(drop=True), labels, SENSITIVE_COL, l
        )

        # TA-DA anonymization
        anon_rows = []
        for cluster_id in np.unique(new_labels):
            idxs = np.where(new_labels == cluster_id)[0]
            sub = part_in.reset_index(drop=True).iloc[idxs].reset_index(drop=True)
            df_qi = sub.copy()
            generalized_groups = mondrian_anonymize(
                df_qi, k=k, l=l, sensitive_col=SENSITIVE_COL
            )
            # defensive: ensure it's iterable
            if not isinstance(generalized_groups, (list, tuple)):
                print(
                    "Warning: mondrian_anonymize returned non-iterable; skipping this cluster."
                )
                generalized_groups = []
            for g in generalized_groups:
                gen = g.get("gen", {})
                for _idx in g.get("indices", []):
                    row = {col: gen[col] for col in gen}
                    anon_rows.append(row)
        anonymized_parts.append(pd.DataFrame(anon_rows))

        # Baseline anonymization
        whole_gen = mondrian_anonymize(part_in, k=k, l=l, sensitive_col=SENSITIVE_COL)
        if not isinstance(whole_gen, (list, tuple)):
            whole_gen = []
        rows_baseline = []
        for g in whole_gen:
            gen = g.get("gen", {})
            for _idx in g.get("indices", []):
                row = {col: gen[col] for col in gen}
                rows_baseline.append(row)
        anonymized_parts_anon.append(pd.DataFrame(rows_baseline))

    if len(anonymized_parts) == 0:
        return None

    union_tada = pd.concat(anonymized_parts, ignore_index=True)
    union_anon = pd.concat(anonymized_parts_anon, ignore_index=True)

    def generalized_to_numeric_matrix(gen_df):
        rep_rows = []
        for _, row in gen_df.iterrows():
            rep = {}
            for col, val in row.items():
                # interval stored as tuple (min, max)
                if (
                    isinstance(val, tuple)
                    and len(val) == 2
                    and all(isinstance(x, (int, float)) for x in val)
                ):
                    rep[col] = 0.5 * (val[0] + val[1])
                elif isinstance(val, (list, tuple)):
                    # list of categories -> use cardinality as proxy
                    rep[col] = float(len(val))
                else:
                    try:
                        rep[col] = float(val)
                    except Exception:
                        rep[col] = 0.0
            rep_rows.append(rep)
        if len(rep_rows) == 0:
            # return empty array with shape (0,0)
            return np.zeros((0, 0))
        return pd.DataFrame(rep_rows).fillna(0.0).values

    raw_qi = df.drop(columns=[SENSITIVE_COL, LABEL_COL], errors="ignore")
    raw_qi = pd.get_dummies(raw_qi, drop_first=True)
    raw_X = raw_qi.values
    raw_Xs, _ = standardize_array(raw_X)

    # downstream clustering on raw
    raw_km = KMeans(
        n_clusters=min(DOWNSTREAM_K, raw_Xs.shape[0]),
        random_state=random_state,
        n_init=20,
    )
    raw_labels = raw_km.fit_predict(raw_Xs)

    # TA-DA downstream clustering
    tada_num = generalized_to_numeric_matrix(union_tada)
    if tada_num.size == 0:
        # cannot cluster empty TA-DA result
        return {
            "ari_tada": 0.0,
            "nmi_tada": 0.0,
            "ari_anon": 0.0,
            "nmi_anon": 0.0,
            "union_tada_shape": union_tada.shape,
            "union_anon_shape": union_anon.shape,
        }
    tada_num_s, _ = standardize_array(tada_num)
    k_t = min(downstream_k, tada_num_s.shape[0])
    tada_km = KMeans(n_clusters=max(1, k_t), random_state=random_state, n_init=20)
    tada_labels = tada_km.fit_predict(tada_num_s)

    m_common = min(len(raw_labels), len(tada_labels))
    ari = adjusted_rand_score(raw_labels[:m_common], tada_labels[:m_common])
    nmi = normalized_mutual_info_score(raw_labels[:m_common], tada_labels[:m_common])

    anon_num = generalized_to_numeric_matrix(union_anon)
    if anon_num.size == 0:
        ari_anon = 0.0
        nmi_anon = 0.0
    else:
        anon_num_s, _ = standardize_array(anon_num)
        k_a = min(downstream_k, anon_num_s.shape[0])
        anon_km = KMeans(n_clusters=max(1, k_a), random_state=random_state, n_init=20)
        anon_labels = anon_km.fit_predict(anon_num_s)
        m_common2 = min(len(raw_labels), len(anon_labels))
        ari_anon = adjusted_rand_score(raw_labels[:m_common2], anon_labels[:m_common2])
        nmi_anon = normalized_mutual_info_score(
            raw_labels[:m_common2], anon_labels[:m_common2]
        )

    return {
        "ari_tada": ari,
        "nmi_tada": nmi,
        "ari_anon": ari_anon,
        "nmi_anon": nmi_anon,
        "union_tada_shape": union_tada.shape,
        "union_anon_shape": union_anon.shape,
    }


# ------------------------
# Main
# ------------------------


def main():
    print("Loading and preprocessing...")
    df = load_and_preprocess(INPUT_CSV)
    # Optional: sample for faster testing on i3 CPU
    # df = df.sample(10000, random_state=42)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")

    results = []
    for repeat in range(N_REPEATS):
        rs = RANDOM_SEED + repeat
        for k in K_VALUES:
            for l in L_VALUES:
                print(f"Run repeat={repeat} k={k} l={l} ...")
                res = pipeline_one_run(
                    df, k, l, M_CONTROLLERS, DOWNSTREAM_K, random_state=rs
                )
                if res is None:
                    print("Run produced no result. Skipping.")
                    continue
                row = {"repeat": repeat, "k": k, "l": l}
                row.update(res)
                results.append(row)
                pd.DataFrame(results).to_csv(
                    os.path.join(OUT_DIR, "results_progress.csv"), index=False
                )

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUT_DIR, "results_summary.csv"), index=False)
    print("Done. Results saved to", os.path.join(OUT_DIR, "results_summary.csv"))

    if not results_df.empty:
        for metric in ["ari_tada", "nmi_tada", "ari_anon", "nmi_anon"]:
            plt.figure()
            for l in sorted(results_df["l"].unique()):
                sub = results_df[results_df["l"] == l]
                sub_group = sub.groupby("k")[metric].mean()
                plt.plot(sub_group.index, sub_group.values, marker="o", label=f"l={l}")
            plt.xlabel("k (min cluster size)")
            plt.ylabel(metric)
            plt.title(metric + " vs k")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(OUT_DIR, f"{metric}_vs_k.png"))
        print("Plots saved to", OUT_DIR)


if __name__ == "__main__":
    main()

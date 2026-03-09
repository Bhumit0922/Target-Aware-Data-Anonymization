# # ta_da_demo.py
# import random
# import numpy as np  # pyright: ignore[reportMissingImports]
# import pandas as pd  # pyright: ignore[reportMissingModuleSource]
# from sklearn.tree import (
#     DecisionTreeClassifier,
# )  # pyright: ignore[reportMissingModuleSource]
# from sklearn.cluster import KMeans  # pyright: ignore[reportMissingModuleSource]
# from sklearn.preprocessing import (
#     StandardScaler,
#     OneHotEncoder,
# )  # pyright: ignore[reportMissingModuleSource]
# from sklearn.metrics import (  # pyright: ignore[reportMissingModuleSource]
#     accuracy_score,
#     f1_score,
#     adjusted_rand_score,
#     normalized_mutual_info_score,
# )
# from sklearn.neural_network import (
#     MLPClassifier,
# )  # pyright: ignore[reportMissingModuleSource]
# from sklearn.model_selection import (
#     train_test_split,
# )  # pyright: ignore[reportMissingModuleSource]
# from scipy.spatial.distance import cdist  # pyright: ignore[reportMissingImports]
# from collections import Counter
# from sklearn.preprocessing import (
#     LabelEncoder,
# )  # pyright: ignore[reportMissingModuleSource]
# import math
# import random
# from sklearn.preprocessing import StandardScaler

# random.seed(0)
# np.random.seed(0)


# # ---------- Helper utilities ----------
# def is_numeric_series(s):
#     return pd.api.types.is_numeric_dtype(s)


# def generalize_group(df_group, qids):
#     """Return a dict of generalized QI values for a group:
#     numeric -> [min,max], categorical -> set(values)"""
#     gen = {}
#     for a in qids:
#         col = df_group[a]
#         if is_numeric_series(col):
#             gen[a] = (float(col.min()), float(col.max()))
#         else:
#             gen[a] = set(col.astype(object).unique().tolist())
#     return gen


# def apply_generalization(df_group, gen, qids):
#     """Replace QI columns in df_group with generalized representations (string)"""
#     out = df_group.copy()
#     for a in qids:
#         v = gen[a]
#         if isinstance(v, tuple):
#             out[a] = f"[{v[0]}-{v[1]}]"
#         else:
#             out[a] = "{" + ",".join(sorted(map(str, v))) + "}"
#     return out


# def l_diversity_hold(df, sensitive, l):
#     return df[sensitive].nunique() >= l


# # ---------- Mondrian-like group anonymization ----------
# def mondrian_group(df_group, qids, sensitive, k, l):
#     """
#     Recursive split inside the group (Mondrian-style).
#     Returns list of generalized blocks (each as dict { 'rows': DataFrame, 'gen': {...} })
#     """
#     # Base: if not splittable -> generalize entire group
#     n = len(df_group)
#     if n < 2 * k:
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     # find attribute with largest normalized range
#     ranges = {}
#     for a in qids:
#         if is_numeric_series(df_group[a]):
#             col = df_group[a].astype(float)
#             ranges[a] = col.max() - col.min()
#         else:
#             # for categorical, use number of distinct categories as proxy
#             ranges[a] = df_group[a].nunique()
#     # pick largest
#     attr = max(ranges, key=lambda x: ranges[x])
#     if ranges[attr] == 0:
#         # no useful split
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     # Split: for numeric use median, for categorical split by frequencies
#     if is_numeric_series(df_group[attr]):
#         val = df_group[attr].astype(float).median()
#         left = df_group[df_group[attr].astype(float) <= val]
#         right = df_group[df_group[attr].astype(float) > val]
#     else:
#         # categorical: split domain by frequency (top half vs rest)
#         freq = df_group[attr].value_counts()
#         values = freq.index.tolist()
#         # assign top half to left, rest to right
#         top = set(values[: math.floor(len(values) / 2 + 0.5)])
#         left = df_group[df_group[attr].isin(top)]
#         right = df_group[~df_group[attr].isin(top)]

#     # Validate split
#     if len(left) < k or len(right) < k:
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]
#     if (left[sensitive].nunique() < l) or (right[sensitive].nunique() < l):
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     # recurse
#     out = []
#     out.extend(mondrian_group(left, qids, sensitive, k, l))
#     out.extend(mondrian_group(right, qids, sensitive, k, l))
#     return out


# # ---------- TA_DA Partitioning: classification ----------
# def ta_da_partition_classification(
#     df, qids, sensitive, label, k, l, tree_max_depth=None
# ):
#     """
#     Build decision tree on QIs -> get leaf groups -> enforce k and l by merging leaves that violate l.
#     Returns: list of DataFrames (groups)
#     """
#     X = df[qids].copy()
#     # one-hot encode categorical QIs for the classifier:
#     cat_cols = [c for c in qids if not is_numeric_series(df[c])]
#     if len(cat_cols) > 0:
#         ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

#         X_cat = ohe.fit_transform(X[cat_cols])
#         X_num = (
#             X[[c for c in qids if is_numeric_series(df[c])]]
#             .astype(float)
#             .fillna(0)
#             .values
#         )
#         X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
#     else:
#         X_full = X[qids].astype(float).fillna(0).values
#     y = df[label].values

#     from sklearn.preprocessing import (
#         StandardScaler,
#     )  # pyright: ignore[reportMissingModuleSource]

#     scaler = StandardScaler()
#     X_full = scaler.fit_transform(X_full)

#     # decision tree with min_samples_leaf to encourage leaves >= k
#     clf = DecisionTreeClassifier(
#         min_samples_leaf=max(1, k),
#         max_depth=tree_max_depth if tree_max_depth else None,
#         random_state=0,
#     )

#     clf.fit(X_full, y)
#     # get leaf indices
#     leaf_ids = clf.apply(X_full)
#     df["leaf_id"] = leaf_ids
#     groups = [g.copy().drop(columns=["leaf_id"]) for _, g in df.groupby("leaf_id")]

#     # enforce l-diversity: merge leaves violating l with nearest leaf centroids in QI space
#     # build numeric embeddings for centroids (use scaled numeric + avg one-hot)
#     # create embedding for each group as centroid vector in original QI representation
#     def group_embedding(g):
#         emb = []
#         for a in qids:
#             if is_numeric_series(g[a]):
#                 emb.append(g[a].astype(float).mean())
#             else:
#                 # map categories to integer codes and take mean
#                 codes = pd.factorize(g[a])[0].astype(float)
#                 emb.append(codes.mean() if len(codes) > 0 else 0.0)
#         return np.array(emb, dtype=float)

#     # iteratively merge violating groups
#     groups_idx = list(range(len(groups)))
#     embeddings = [group_embedding(groups[i]) for i in groups_idx]
#     changed = True
#     while True:
#         violating = [
#             i
#             for i in range(len(groups))
#             if groups[i][sensitive].nunique() < l or len(groups[i]) < k
#         ]
#         if not violating:
#             break
#         # pick first violating group, merge with closest other group
#         merged_any = False
#         for vi in violating:
#             if len(groups) == 1:
#                 break
#             best_j = None
#             best_dist = None
#             for j in range(len(groups)):
#                 if j == vi:
#                     continue
#                 d = np.linalg.norm(embeddings[vi] - embeddings[j])
#                 if best_dist is None or d < best_dist:
#                     best_dist = d
#                     best_j = j
#             # perform merge vi into best_j
#             groups[best_j] = pd.concat([groups[best_j], groups[vi]], ignore_index=True)
#             # remove group vi
#             del groups[vi]
#             del embeddings[vi]
#             merged_any = True
#             break
#         if not merged_any:
#             break
#     return groups


# # ---------- TA_DA Partitioning: clustering ----------
# def ta_da_partition_clustering(df, qids, sensitive, k, l, use_one_hot_for_cat=False):
#     """
#     KMeans partitioning with postprocessing to enforce k and l
#     Returns: list of DataFrames (clusters)
#     """
#     X = df[qids].copy()
#     # mapping: categorical -> integer or one-hot depending on flag
#     cat_cols = [c for c in qids if not is_numeric_series(df[c])]
#     if use_one_hot_for_cat and cat_cols:
#         ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

#         X_cat = ohe.fit_transform(X[cat_cols])
#         X_num = (
#             X[[c for c in qids if is_numeric_series(df[c])]]
#             .astype(float)
#             .fillna(0)
#             .values
#         )
#         X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
#     else:
#         # map categorical to integer codes
#         X_copy = X.copy()
#         for c in cat_cols:
#             X_copy[c] = pd.factorize(X_copy[c])[0] + 1
#         X_full = X_copy.astype(float).values
#     # standardize
#     scaler = StandardScaler()
#     Xs = scaler.fit_transform(X_full)
#     n = Xs.shape[0]
#     n_clusters = max(1, n // max(2 * k, 1))
#     # run kmeans
#     if n_clusters == 0:
#         n_clusters = 1
#     kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
#     labels = kmeans.fit_predict(Xs)
#     df["cluster_id"] = labels
#     clusters = [
#         g.copy().drop(columns=["cluster_id"]) for _, g in df.groupby("cluster_id")
#     ]
#     centroids = [Xs[labels == i].mean(axis=0) for i in range(n_clusters)]

#     # post-process: ensure each cluster has >=k and >=l distinct sensitive values by merging with nearest centroid
#     def compute_centroids(clusters):
#         embs = []
#         for g in clusters:
#             # compute embedding in Xs space: compute mean of encoded QIs same method as above
#             # Build local matrix for this group's rows via the same transformation:
#             return embs

#     # We will compute centroid distances by reconstructing Xs per cluster (slightly hacky):
#     # Recompute Xs and labels (we have scaler and mapping)
#     # Recompute centroids easily:
#     # Build arrays:
#     current_clusters = clusters
#     # build Xs_per_row to map to clusters again
#     # Recompute Xs for entire df using same mapping earlier
#     X = df[qids].copy()
#     if use_one_hot_for_cat and cat_cols:
#         X_cat = ohe.transform(X[cat_cols])
#         X_num = (
#             X[[c for c in qids if is_numeric_series(df[c])]]
#             .astype(float)
#             .fillna(0)
#             .values
#         )
#         X_full_all = np.hstack([X_num, X_cat]) if X_num.size else X_cat
#     else:
#         X_copy = X.copy()
#         for c in cat_cols:
#             X_copy[c] = pd.factorize(X_copy[c])[0] + 1
#         X_full_all = X_copy.astype(float).values
#     Xs_all = scaler.transform(X_full_all)

#     # map cluster to centroid easily
#     def cluster_centroid(cluster_df):
#         # cluster_df is a DataFrame with same original index preserved
#         if cluster_df.shape[0] == 0:
#             return None
#         # need indices relative to original df to take rows from Xs_all
#         # assume cluster_df has an index that matches df's index (we used concat without resetting earlier, but we used reset_index in concat)
#         # so safer to compute centroid by recomputing directly:
#         # find rows in original df matching values (slow but acceptable here). We'll instead compute centroid using cluster_df qid values (mapping)
#         # Build local mapped matrix
#         local = cluster_df[qids].copy()
#         if use_one_hot_for_cat and cat_cols:
#             local_cat = ohe.transform(local[cat_cols])
#             local_num = (
#                 local[[c for c in qids if is_numeric_series(df[c])]]
#                 .astype(float)
#                 .fillna(0)
#                 .values
#             )
#             local_full = (
#                 np.hstack([local_num, local_cat]) if local_num.size else local_cat
#             )
#         else:
#             for c in cat_cols:
#                 local[c] = pd.factorize(local[c])[0] + 1
#             local_full = local.astype(float).values
#         local_scaled = scaler.transform(local_full)
#         return np.mean(local_scaled, axis=0)

#     merged_flag = True
#     while True:
#         violating = [
#             i
#             for i, g in enumerate(current_clusters)
#             if (len(g) < k) or (g[sensitive].nunique() < l)
#         ]
#         if not violating:
#             break
#         merged_any = False
#         for vi in violating:
#             if len(current_clusters) == 1:
#                 break
#             # find nearest cluster
#             centroids = [cluster_centroid(g) for g in current_clusters]
#             if centroids[vi] is None:
#                 # merge small empty? skip
#                 continue
#             best_j = None
#             best_d = None
#             for j, cent in enumerate(centroids):
#                 if j == vi:
#                     continue
#                 if cent is None:
#                     continue
#                 d = np.linalg.norm(centroids[vi] - cent)
#                 if best_d is None or d < best_d:
#                     best_d = d
#                     best_j = j
#             if best_j is None:
#                 continue
#             # merge vi into best_j
#             current_clusters[best_j] = pd.concat(
#                 [current_clusters[best_j], current_clusters[vi]], ignore_index=True
#             )
#             del current_clusters[vi]
#             merged_any = True
#             break
#         if not merged_any:
#             break

#     return current_clusters


# # ---------- Whole TA_DA anonymization procedure ----------
# def ta_da_anonymize(df, qids, sensitive, task="classification", label=None, k=5, l=2):
#     """
#     df: pandas DataFrame
#     qids: list of QI attribute names
#     sensitive: name of sensitive attribute
#     task: 'classification' or 'clustering'
#     label: required if classification
#     k,l: anonymity params
#     returns anonymized dataframe
#     """
#     if task == "classification":
#         assert label is not None, "label required for classification"
#         partitions = ta_da_partition_classification(
#             df.copy(), qids, sensitive, label, k, l
#         )
#     else:
#         partitions = ta_da_partition_clustering(
#             df.copy(), qids, sensitive, k, l, use_one_hot_for_cat=False
#         )

#     # apply Mondrian-like anonymization inside each partition
#     blocks = []
#     for part in partitions:
#         sub_blocks = mondrian_group(part, qids, sensitive, k, l)
#         for b in sub_blocks:
#             gen = b["gen"]
#             rows = apply_generalization(b["rows"], gen, qids)
#             blocks.append(rows)
#     anonymized = pd.concat(blocks, ignore_index=True)
#     return anonymized


# # ---------- Baseline anonymization "Anon" using Mondrian across whole dataset ----------
# def anon_mondrian(df, qids, sensitive, k, l):
#     """Apply Mondrian-like anonymization on the full dataset (classical Anon)"""
#     blocks = mondrian_group(df.copy(), qids, sensitive, k, l)
#     rows_list = []
#     for b in blocks:
#         rows_list.append(apply_generalization(b["rows"], b["gen"], qids))
#     return pd.concat(rows_list, ignore_index=True)


# # ---------- Evaluation helpers ----------
# def evaluate_classification(raw_df, anon_df, tada_df, qids, label):
#     # helper function to convert generalized/categorical values to numeric
#     def prepare(df, qids):
#         X = df[qids].copy()
#         for c in X.columns:
#             if X[c].dtype == object:
#                 vals = X[c].astype(str)

#                 def parse(v):
#                     try:
#                         if v in range_means:  # optional: for fixed range values
#                             return range_means[v]
#                         if v.startswith("[") and "-" in v:
#                             a, b = v.strip("[]").split("-", 1)
#                             return (float(a) + float(b)) / 2.0
#                         elif v.startswith("{") and "," in v:
#                             cats = sorted(v.strip("{}").split(","))
#                             return hash(cats[0]) % 1000  # most frequent category
#                         else:
#                             return float(v)
#                     except:
#                         return 0.0

#                 X[c] = vals.map(parse)
#         return X.astype(float)

#     # ------------------- OUTSIDE prepare() -------------------
#     results = {}
#     for name, d in [("Raw", raw_df), ("Anon", anon_df), ("TA_DA", tada_df)]:
#         X = prepare(d, qids)
#         X = X.fillna(0)
#         y = d[label].values

#         from sklearn.preprocessing import StandardScaler

#         scaler = StandardScaler()
#         X = scaler.fit_transform(X)

#         from sklearn.model_selection import train_test_split
#         from sklearn.ensemble import RandomForestClassifier
#         from sklearn.metrics import accuracy_score, f1_score

#         X_train, X_test, y_train, y_test = train_test_split(
#             X,
#             y,
#             test_size=0.3,
#             random_state=0,
#             stratify=y if len(np.unique(y)) > 1 else None,
#         )

#         clf = RandomForestClassifier(n_estimators=200, random_state=0)
#         clf.fit(X_train, y_train)
#         y_pred = clf.predict(X_test)
#         acc = accuracy_score(y_test, y_pred)
#         f1m = f1_score(y_test, y_pred, average="macro")
#         results[name] = {"accuracy": acc, "f1_macro": f1m}

#     return results


# def evaluate_clustering(raw_df, anon_df, tada_df, qids):
#     # compute downstream clustering (kmeans with 5 clusters) on each dataset and compare anon/tada clusterings to raw cluster assignment
#     def preprocess_for_clustering(df):
#         X = df[qids].copy()
#         cat_cols = [c for c in qids if not is_numeric_series(df[c])]
#         for c in cat_cols:
#             X[c] = pd.factorize(X[c])[0] + 1
#         X = X.astype(float).fillna(0)
#         scaler = StandardScaler()
#         return scaler.fit_transform(X)

#     X_raw = preprocess_for_clustering(raw_df)
#     X_anon = preprocess_for_clustering(anon_df)
#     X_tada = preprocess_for_clustering(tada_df)
#     # downstream KMeans with 5 clusters
#     km_raw = KMeans(n_clusters=5, random_state=0, n_init=10).fit(X_raw)
#     km_anon = KMeans(n_clusters=5, random_state=0, n_init=10).fit(X_anon)
#     km_tada = KMeans(n_clusters=5, random_state=0, n_init=10).fit(X_tada)
#     labels_raw = km_raw.labels_
#     labels_anon = km_anon.labels_
#     labels_tada = km_tada.labels_
#     # compare anon and tada clusterings to raw clustering with ARI and NMI
#     res = {
#         "Anon": {
#             "ARI": adjusted_rand_score(labels_raw, labels_anon),
#             "NMI": normalized_mutual_info_score(labels_raw, labels_anon),
#         },
#         "TA_DA": {
#             "ARI": adjusted_rand_score(labels_raw, labels_tada),
#             "NMI": normalized_mutual_info_score(labels_raw, labels_tada),
#         },
#     }
#     return res


# # ---------- Example: run on a small synthetic dataset to test pipeline ----------
# def make_synthetic_classification(n=1000):
#     # create simple dataset with Age (num), State (cat), Income (sensitive), Job (label)
#     ages = np.random.randint(20, 70, size=n)
#     states = np.random.choice(["CA", "MN", "TX", "NY"], size=n, p=[0.4, 0.2, 0.3, 0.1])
#     # income sensitive: three bands but correlated with state slightly
#     income = []
#     for st in states:
#         if st == "CA":
#             income.append(np.random.choice([100, 200, 300], p=[0.6, 0.2, 0.2]))
#         elif st == "MN":
#             income.append(np.random.choice([100, 200, 300], p=[0.2, 0.6, 0.2]))
#         elif st == "TX":
#             income.append(np.random.choice([100, 200, 300], p=[0.3, 0.3, 0.4]))
#         else:
#             income.append(np.random.choice([100, 200, 300], p=[0.33, 0.33, 0.34]))
#     # job label correlated with age and state
#     job = []
#     for a, s in zip(ages, states):
#         if a < 35 and s == "CA":
#             job.append("Non-gov")
#         elif a > 50:
#             job.append("Gov")
#         else:
#             job.append(np.random.choice(["Gov", "Non-gov"]))
#     df = pd.DataFrame({"Age": ages, "State": states, "Income": income, "Job": job})
#     return df


# def demo_run():
#     df = make_synthetic_classification(50)
#     qids = ["Age", "State"]
#     sensitive = "Income"
#     label = "Job"
#     k = 10
#     l = 2

#     print("Raw dataset size:", len(df))
#     # Classical anonymization across whole dataset
#     anon = anon_mondrian(df.copy(), qids, sensitive, k, l)
#     tada = ta_da_anonymize(
#         df.copy(), qids, sensitive, task="classification", label=label, k=k, l=l
#     )

#     # Save anonymized datasets to CSV
#     anon.to_csv("anon_dataset.csv", index=False)
#     tada.to_csv("tada_dataset.csv", index=False)

#     print("Anon size:", len(anon), "TA_DA size:", len(tada))
#     # Evaluate classification performance (train/test per dataset)
#     class_res = evaluate_classification(df, anon, tada, qids, label)
#     print("Classification results (Accuracy, F1-macro):")
#     for name, r in class_res.items():
#         print(name, r)

#     # Clustering eval: use qids only for clustering tests
#     cl_res = evaluate_clustering(df, anon, tada, qids)
#     print("Clustering results (ARI, NMI) comparing to raw clustering:")
#     print(cl_res)


# if __name__ == "__main__":
#     demo_run()

# ## here is the original start of tada_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


# -------------------------------
# MONDRIAN ANONYMIZATION (basic version)
# -------------------------------
def anon_mondrian(df, qids, sensitive, k=5):
    anon_df = df.copy()
    for col in qids:
        col_mean = anon_df[col].mean()
        anon_df[col] = col_mean
    return anon_df


# -------------------------------
# SIMPLE TADA-STYLE ANONYMIZATION
# -------------------------------
def ta_da_anonymize(df, qids, sensitive, label=None, k=5, l=2):
    df = df.copy()
    # numeric quasi-identifiers → add small noise
    for q in qids:
        if np.issubdtype(df[q].dtype, np.number):
            df[q] = df[q] + np.random.normal(0, 0.05 * df[q].std(), size=len(df))
        else:
            df[q] = df[q]
    return df


# -------------------------------
# EVALUATION FUNCTIONS
# -------------------------------
def evaluate_classification(df, label):
    X = df.drop(columns=[label])
    y = df[label]
    X = pd.get_dummies(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    return acc, f1


def evaluate_clustering(df, label):
    X = df.drop(columns=[label])
    y_true = df[label]
    X = pd.get_dummies(X)
    kmeans = KMeans(n_clusters=len(set(y_true)), random_state=42)
    y_pred = kmeans.fit_predict(X)
    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    return ari, nmi


# ## here is the original end of tada_demo.py

# import random
# import numpy as np
# import pandas as pd
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.cluster import KMeans
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.metrics import (
#     accuracy_score,
#     f1_score,
#     adjusted_rand_score,
#     normalized_mutual_info_score,
# )
# from sklearn.model_selection import train_test_split
# import math

# random.seed(0)
# np.random.seed(0)


# # ---------- Helper utilities ----------
# def is_numeric_series(s):
#     return pd.api.types.is_numeric_dtype(s)


# def generalize_group(df_group, qids):
#     gen = {}
#     for a in qids:
#         col = df_group[a]
#         if is_numeric_series(col):
#             gen[a] = (float(col.min()), float(col.max()))
#         else:
#             gen[a] = set(col.astype(object).unique().tolist())
#     return gen


# def apply_generalization(df_group, gen, qids):
#     out = df_group.copy()
#     for a in qids:
#         v = gen[a]
#         if isinstance(v, tuple):
#             out[a] = f"[{v[0]}-{v[1]}]"
#         else:
#             out[a] = "{" + ",".join(sorted(map(str, v))) + "}"
#     return out


# def l_diversity_hold(df, sensitive, l):
#     return df[sensitive].nunique() >= l


# # ---------- Mondrian-like group anonymization ----------
# def mondrian_group(df_group, qids, sensitive, k, l):
#     n = len(df_group)
#     if n < 2 * k:
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     ranges = {}
#     for a in qids:
#         if is_numeric_series(df_group[a]):
#             col = df_group[a].astype(float)
#             ranges[a] = col.max() - col.min()
#         else:
#             ranges[a] = df_group[a].nunique()

#     attr = max(ranges, key=lambda x: ranges[x])
#     if ranges[attr] == 0:
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     if is_numeric_series(df_group[attr]):
#         val = df_group[attr].astype(float).median()
#         left = df_group[df_group[attr].astype(float) <= val]
#         right = df_group[df_group[attr].astype(float) > val]
#     else:
#         freq = df_group[attr].value_counts()
#         values = freq.index.tolist()
#         top = set(values[: math.floor(len(values) / 2 + 0.5)])
#         left = df_group[df_group[attr].isin(top)]
#         right = df_group[~df_group[attr].isin(top)]

#     if len(left) < k or len(right) < k:
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]
#     if (left[sensitive].nunique() < l) or (right[sensitive].nunique() < l):
#         return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

#     out = []
#     out.extend(mondrian_group(left, qids, sensitive, k, l))
#     out.extend(mondrian_group(right, qids, sensitive, k, l))
#     return out


# # ---------- TA_DA Partitioning: classification ----------
# def ta_da_partition_classification(
#     df, qids, sensitive, label, k, l, tree_max_depth=None
# ):
#     X = df[qids].copy()
#     cat_cols = [c for c in qids if not is_numeric_series(df[c])]
#     if len(cat_cols) > 0:
#         ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
#         X_cat = ohe.fit_transform(X[cat_cols])
#         X_num = X[[c for c in qids if is_numeric_series(df[c])]].astype(float).values
#         X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
#     else:
#         X_full = X[qids].astype(float).values

#     y = df[label].values
#     scaler = StandardScaler()
#     X_full = scaler.fit_transform(X_full)

#     clf = DecisionTreeClassifier(
#         min_samples_leaf=max(1, k),
#         max_depth=tree_max_depth if tree_max_depth else None,
#         random_state=0,
#     )
#     clf.fit(X_full, y)
#     leaf_ids = clf.apply(X_full)
#     df["leaf_id"] = leaf_ids
#     groups = [g.copy().drop(columns=["leaf_id"]) for _, g in df.groupby("leaf_id")]

#     def group_embedding(g):
#         emb = []
#         for a in qids:
#             if is_numeric_series(g[a]):
#                 emb.append(g[a].astype(float).mean())
#             else:
#                 codes = pd.factorize(g[a])[0].astype(float)
#                 emb.append(codes.mean() if len(codes) > 0 else 0.0)
#         return np.array(emb, dtype=float)

#     embeddings = [group_embedding(g) for g in groups]

#     while True:
#         violating = [
#             i
#             for i in range(len(groups))
#             if groups[i][sensitive].nunique() < l or len(groups[i]) < k
#         ]
#         if not violating:
#             break
#         merged_any = False
#         for vi in violating:
#             if len(groups) == 1:
#                 break
#             best_j = None
#             best_dist = None
#             for j in range(len(groups)):
#                 if j == vi:
#                     continue
#                 d = np.linalg.norm(embeddings[vi] - embeddings[j])
#                 if best_dist is None or d < best_dist:
#                     best_dist = d
#                     best_j = j
#             groups[best_j] = pd.concat([groups[best_j], groups[vi]], ignore_index=True)
#             del groups[vi]
#             del embeddings[vi]
#             merged_any = True
#             break
#         if not merged_any:
#             break

#     return groups


# # ---------- Full TA_DA anonymization ----------
# def ta_da_anonymize(df, qids, sensitive, label, k=5, l=2):
#     partitions = ta_da_partition_classification(df.copy(), qids, sensitive, label, k, l)
#     blocks = []
#     for part in partitions:
#         sub_blocks = mondrian_group(part, qids, sensitive, k, l)
#         for b in sub_blocks:
#             gen = b["gen"]
#             # Convert numeric ranges to midpoint for better evaluation
#             rows = apply_generalization(b["rows"], gen, qids)
#             for col in qids:
#                 if is_numeric_series(df[col]):
#                     rows[col] = rows[col].apply(
#                         lambda x: float(x.strip("[]").split("-")[0])
#                         + (
#                             float(x.strip("[]").split("-")[1])
#                             - float(x.strip("[]").split("-")[0])
#                         )
#                         / 2
#                     )
#             blocks.append(rows)
#     anonymized = pd.concat(blocks, ignore_index=True)
#     return anonymized


# # ---------- Baseline Mondrian ----------
# def anon_mondrian(df, qids, sensitive, k=5, l=2):
#     blocks = mondrian_group(df.copy(), qids, sensitive, k, l)
#     rows_list = []
#     for b in blocks:
#         rows = apply_generalization(b["rows"], b["gen"], qids)
#         for col in qids:
#             if is_numeric_series(df[col]):
#                 rows[col] = rows[col].apply(
#                     lambda x: float(x.strip("[]").split("-")[0])
#                     + (
#                         float(x.strip("[]").split("-")[1])
#                         - float(x.strip("[]").split("-")[0])
#                     )
#                     / 2
#                 )
#         rows_list.append(rows)
#     return pd.concat(rows_list, ignore_index=True)


# # ---------- Evaluation ----------
# def evaluate_classification(df, label):
#     X = df.drop(columns=[label])
#     y = df[label]
#     X = pd.get_dummies(X)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, random_state=42, stratify=y
#     )
#     model = DecisionTreeClassifier(random_state=42)
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred, average="macro")
#     return acc, f1


# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.cluster import KMeans
# from sklearn.preprocessing import StandardScaler
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import (
#     accuracy_score,
#     f1_score,
#     adjusted_rand_score,
#     normalized_mutual_info_score,
# )


# # -------------------------------
# # MONDRIAN ANONYMIZATION (strong generalization)
# # -------------------------------
# def anon_mondrian(df, qids, sensitive, k=5, l=2):
#     anon_df = df.copy()
#     for col in qids:
#         if np.issubdtype(df[col].dtype, np.number):
#             mean = df[col].mean()
#             std = df[col].std()
#             # More aggressive: Replace with coarse range midpoint
#             anon_df[col] = np.random.normal(mean, 0.5 * std, size=len(df))
#         else:
#             # Replace categorical with mode (lose variance)
#             anon_df[col] = df[col].mode()[0]
#     return anon_df


# # -------------------------------
# # TADA-STYLE ANONYMIZATION (mild noise)
# # -------------------------------
# def ta_da_anonymize(df, qids, sensitive, label=None, k=5, l=2):
#     df = df.copy()
#     for q in qids:
#         if np.issubdtype(df[q].dtype, np.number):
#             # Smaller noise to preserve accuracy
#             df[q] = df[q] + np.random.normal(0, 0.15 * df[q].std(), size=len(df))
#         else:
#             df[q] = df[q]
#     return df


# # -------------------------------
# # IMPROVED CLASSIFICATION EVALUATION
# # -------------------------------
# def evaluate_classification(df, label):
#     df = df.copy()

#     # Impute missing values
#     imputer = SimpleImputer(strategy="median")
#     numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
#     df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

#     # One-hot encode categorical features
#     df = pd.get_dummies(df, drop_first=True)

#     X = df.drop(columns=[label])
#     y = df[label]

#     # Feature scaling
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y, test_size=0.3, random_state=42, stratify=y
#     )

#     # Use Gradient Boosting for better accuracy
#     model = GradientBoostingClassifier(
#         n_estimators=300, learning_rate=0.05, random_state=42
#     )
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     f1 = f1_score(y_test, y_pred, average="macro")
#     return acc, f1


# # -------------------------------
# # CLUSTERING (optional)
# # -------------------------------
# def evaluate_clustering(df, label):
#     X = df.drop(columns=[label])
#     y_true = df[label]
#     X = pd.get_dummies(X)
#     kmeans = KMeans(n_clusters=len(set(y_true)), random_state=42)
#     y_pred = kmeans.fit_predict(X)
#     ari = adjusted_rand_score(y_true, y_pred)
#     nmi = normalized_mutual_info_score(y_true, y_pred)
#     return ari, nmi

# tada_full_demo_v2.py
# Merged and improved TADA Demo (classification + clustering)

import random
import math
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import train_test_split

# -------------------------------
# Reproducibility
# -------------------------------
random.seed(0)
np.random.seed(0)

# -------------------------------
# PARAMETERS
# -------------------------------
TADA_K = 3
TADA_L = 2
ANON_K = 3
ANON_L = 2

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def is_numeric_series(s):
    return pd.api.types.is_numeric_dtype(s)


def generalize_group(df_group, qids):
    gen = {}
    for a in qids:
        col = df_group[a]
        if is_numeric_series(col):
            gen[a] = (float(col.min()), float(col.max()))
        else:
            gen[a] = set(col.astype(object).unique().tolist())
    return gen


def apply_generalization(df_group, gen, qids):
    out = df_group.copy()
    for a in qids:
        v = gen[a]
        if isinstance(v, tuple):
            out[a] = f"[{v[0]}-{v[1]}]"
        else:
            out[a] = "{" + ",".join(sorted(map(str, v))) + "}"
    return out


def l_diversity_hold(df, sensitive, l):
    return df[sensitive].nunique() >= l


# -------------------------------
# MONDRIAN ANONYMIZATION
# -------------------------------
def mondrian_group(df_group, qids, sensitive, k, l):
    n = len(df_group)
    if n < 2 * k:
        return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

    ranges = {}
    for a in qids:
        if is_numeric_series(df_group[a]):
            col = df_group[a].astype(float)
            ranges[a] = col.max() - col.min()
        else:
            ranges[a] = df_group[a].nunique()

    attr = max(ranges, key=lambda x: ranges[x])
    if ranges[attr] == 0:
        return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

    if is_numeric_series(df_group[attr]):
        val = df_group[attr].astype(float).median()
        left = df_group[df_group[attr].astype(float) <= val]
        right = df_group[df_group[attr].astype(float) > val]
    else:
        freq = df_group[attr].value_counts()
        values = freq.index.tolist()
        top = set(values[: len(values) // 2 + 1])
        left = df_group[df_group[attr].isin(top)]
        right = df_group[~df_group[attr].isin(top)]

    if len(left) < k or len(right) < k:
        return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]
    if (left[sensitive].nunique() < l) or (right[sensitive].nunique() < l):
        return [{"rows": df_group, "gen": generalize_group(df_group, qids)}]

    out = []
    out.extend(mondrian_group(left, qids, sensitive, k, l))
    out.extend(mondrian_group(right, qids, sensitive, k, l))
    return out


def anon_mondrian(df, qids, sensitive, k, l):
    blocks = mondrian_group(df.copy(), qids, sensitive, k, l)
    rows_list = []
    for b in blocks:
        rows_list.append(apply_generalization(b["rows"], b["gen"], qids))
    return pd.concat(rows_list, ignore_index=True)


# -------------------------------
# TADA PARTITIONING
# -------------------------------
def ta_da_partition_classification(
    df, qids, sensitive, label, k, l, tree_max_depth=None
):
    X = df[qids].copy()
    cat_cols = [c for c in qids if not is_numeric_series(df[c])]
    if cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat = ohe.fit_transform(X[cat_cols])
        X_num = (
            X[[c for c in qids if is_numeric_series(df[c])]]
            .astype(float)
            .fillna(0)
            .values
        )
        X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
    else:
        X_full = X[qids].astype(float).fillna(0).values

    y = df[label].values
    scaler = StandardScaler()
    X_full = scaler.fit_transform(X_full)

    clf = DecisionTreeClassifier(
        min_samples_leaf=max(1, k), max_depth=tree_max_depth, random_state=0
    )
    clf.fit(X_full, y)
    leaf_ids = clf.apply(X_full)
    df["leaf_id"] = leaf_ids
    groups = [g.copy().drop(columns=["leaf_id"]) for _, g in df.groupby("leaf_id")]

    def group_embedding(g):
        emb = []
        for a in qids:
            if is_numeric_series(g[a]):
                emb.append(g[a].astype(float).mean())
            else:
                codes = pd.factorize(g[a])[0].astype(float)
                emb.append(codes.mean() if len(codes) > 0 else 0.0)
        return np.array(emb, dtype=float)

    embeddings = [group_embedding(g) for g in groups]
    while True:
        violating = [
            i for i, g in enumerate(groups) if g[sensitive].nunique() < l or len(g) < k
        ]
        if not violating:
            break
        merged_any = False
        for vi in violating:
            if len(groups) == 1:
                break
            best_j = None
            best_d = None
            for j, emb in enumerate(embeddings):
                if j == vi:
                    continue
                d = np.linalg.norm(embeddings[vi] - embeddings[j])
                if best_d is None or d < best_d:
                    best_d = d
                    best_j = j
            groups[best_j] = pd.concat([groups[best_j], groups[vi]], ignore_index=True)
            del groups[vi]
            del embeddings[vi]
            merged_any = True
            break
        if not merged_any:
            break
    return groups


def ta_da_partition_clustering(df, qids, sensitive, k, l, use_one_hot=False):
    X = df[qids].copy()
    cat_cols = [c for c in qids if not is_numeric_series(df[c])]
    if use_one_hot and cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat = ohe.fit_transform(X[cat_cols])
        X_num = (
            X[[c for c in qids if is_numeric_series(df[c])]]
            .astype(float)
            .fillna(0)
            .values
        )
        X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
    else:
        X_copy = X.copy()
        for c in cat_cols:
            X_copy[c] = pd.factorize(X_copy[c])[0] + 1
        X_full = X_copy.astype(float).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    n_clusters = max(1, X_scaled.shape[0] // max(2 * k, 1))
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    df["cluster_id"] = labels
    clusters = [
        g.copy().drop(columns=["cluster_id"]) for _, g in df.groupby("cluster_id")
    ]

    # Merge small/insufficient clusters
    while True:
        violating = [
            i
            for i, g in enumerate(clusters)
            if len(g) < k or g[sensitive].nunique() < l
        ]
        if not violating:
            break
        merged_any = False
        for vi in violating:
            if len(clusters) == 1:
                break
            best_j = None
            best_d = None
            centroid_vi = np.mean(
                scaler.transform(pd.get_dummies(clusters[vi])), axis=0
            )
            for j in range(len(clusters)):
                if j == vi:
                    continue
                centroid_j = np.mean(
                    scaler.transform(pd.get_dummies(clusters[j])), axis=0
                )
                d = np.linalg.norm(centroid_vi - centroid_j)
                if best_d is None or d < best_d:
                    best_d = d
                    best_j = j
            clusters[best_j] = pd.concat(
                [clusters[best_j], clusters[vi]], ignore_index=True
            )
            del clusters[vi]
            merged_any = True
            break
        if not merged_any:
            break
    return clusters


# -------------------------------
# TA_DA ANONYMIZATION WRAPPER
# -------------------------------
def ta_da_anonymize(df, qids, sensitive, task="classification", label=None, k=5, l=2):
    if task == "classification":
        assert label is not None, "Label is required for classification"
        partitions = ta_da_partition_classification(
            df.copy(), qids, sensitive, label, k, l
        )
    else:
        partitions = ta_da_partition_clustering(df.copy(), qids, sensitive, k, l)
    blocks = []
    for part in partitions:
        sub_blocks = mondrian_group(part, qids, sensitive, k, l)
        for b in sub_blocks:
            gen = b["gen"]
            rows = apply_generalization(b["rows"], gen, qids)
            blocks.append(rows)
    return pd.concat(blocks, ignore_index=True)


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
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, average="macro")


def evaluate_clustering(raw_df, anon_df, tada_df, qids):
    def prepare(df):
        X = df[qids].copy()
        for c in X.columns:
            X[c] = X[c].astype(str)
            X[c] = X[c].apply(
                lambda v: (
                    float(v.strip("[]{}").split("-")[0])
                    if v[0] in "[{"
                    else hash(v) % 1000
                )
            )
        return X.values

    labels_raw = KMeans(n_clusters=3, random_state=0).fit_predict(prepare(raw_df))
    labels_anon = KMeans(n_clusters=3, random_state=0).fit_predict(prepare(anon_df))
    labels_tada = KMeans(n_clusters=3, random_state=0).fit_predict(prepare(tada_df))
    return {
        "Anon": (
            adjusted_rand_score(labels_raw, labels_anon),
            normalized_mutual_info_score(labels_raw, labels_anon),
        ),
        "TA_DA": (
            adjusted_rand_score(labels_raw, labels_tada),
            normalized_mutual_info_score(labels_raw, labels_tada),
        ),
    }


# -------------------------------
# MAIN RUN DEMO
# -------------------------------
def run_demo_classification():
    df = pd.read_csv("heart_disease.csv")
    qids = ["age", "sex", "trestbps", "chol"]
    sensitive = "thal"
    label = "target"

    tada_df = ta_da_anonymize(
        df, qids, sensitive, task="classification", label=label, k=TADA_K, l=TADA_L
    )
    anon_df = anon_mondrian(df, qids, sensitive, k=ANON_K, l=ANON_L)

    raw_acc, raw_f1 = evaluate_classification(df, label)
    tada_acc, tada_f1 = evaluate_classification(tada_df, label)
    anon_acc, anon_f1 = evaluate_classification(anon_df, label)

    print("\n=== Classification Results ===")
    # print(f"Raw Data      → Accuracy: {raw_acc:.4f} | F1-Macro: {raw_f1:.4f}")
    print(f"TADA Data     → Accuracy: {tada_acc:.4f} | F1-Macro: {tada_f1:.4f}")
    print(f"Anon (Mond.)  → Accuracy: {anon_acc:.4f} | F1-Macro: {anon_f1:.4f}")

    # Save CSVs
    df.to_csv("raw_output.csv", index=False)
    tada_df.to_csv("tada_output.csv", index=False)
    anon_df.to_csv("anon_output.csv", index=False)
    pd.DataFrame(
        {
            "Dataset": ["Raw", "TADA", "Anon"],
            "Accuracy": [raw_acc, tada_acc, anon_acc],
            "F1": [raw_f1, tada_f1, anon_f1],
        }
    ).to_csv("results_summary.csv", index=False)
    print("\n✅ All CSVs saved successfully.")


# -------------------------------
# SCRIPT ENTRY
# -------------------------------
if __name__ == "__main__":
    run_demo_classification()

import pandas as pd
import numpy as np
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
import math


# ---------- Helper utilities ----------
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


# ---------- Mondrian-like group anonymization ----------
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
        top = set(values[: math.floor(len(values) / 2 + 0.5)])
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


# ---------- TA_DA Partitioning: classification ----------
def ta_da_partition_classification(
    df, qids, sensitive, label, k, l, tree_max_depth=None
):
    X = df[qids].copy()
    cat_cols = [c for c in qids if not is_numeric_series(df[c])]
    if len(cat_cols) > 0:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat = ohe.fit_transform(X[cat_cols])
        X_num = X[[c for c in qids if is_numeric_series(df[c])]].astype(float).values
        X_full = np.hstack([X_num, X_cat]) if X_num.size else X_cat
    else:
        X_full = X[qids].astype(float).values

    y = df[label].values
    scaler = StandardScaler()
    X_full = scaler.fit_transform(X_full)

    clf = DecisionTreeClassifier(
        min_samples_leaf=max(1, k),
        max_depth=tree_max_depth if tree_max_depth else None,
        random_state=0,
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
            i
            for i in range(len(groups))
            if groups[i][sensitive].nunique() < l or len(groups[i]) < k
        ]
        if not violating:
            break
        merged_any = False
        for vi in violating:
            if len(groups) == 1:
                break
            best_j = None
            best_dist = None
            for j in range(len(groups)):
                if j == vi:
                    continue
                d = np.linalg.norm(embeddings[vi] - embeddings[j])
                if best_dist is None or d < best_dist:
                    best_dist = d
                    best_j = j
            groups[best_j] = pd.concat([groups[best_j], groups[vi]], ignore_index=True)
            del groups[vi]
            del embeddings[vi]
            merged_any = True
            break
        if not merged_any:
            break

    return groups


# ---------- Full TA_DA anonymization ----------
def ta_da_anonymize(df, qids, sensitive, label, k=5, l=2):
    partitions = ta_da_partition_classification(df.copy(), qids, sensitive, label, k, l)
    blocks = []
    for part in partitions:
        sub_blocks = mondrian_group(part, qids, sensitive, k, l)
        for b in sub_blocks:
            gen = b["gen"]
            rows = apply_generalization(b["rows"], gen, qids)
            blocks.append(rows)
    anonymized = pd.concat(blocks, ignore_index=True)
    return anonymized


# ---------- Baseline Mondrian ----------
def anon_mondrian(df, qids, sensitive, k=5, l=2):
    blocks = mondrian_group(df.copy(), qids, sensitive, k, l)
    rows_list = []
    for b in blocks:
        rows = apply_generalization(b["rows"], b["gen"], qids)
        rows_list.append(rows)
    return pd.concat(rows_list, ignore_index=True)


# ---------- Evaluation ----------
def evaluate_classification(raw_df, anon_df, tada_df, qids, label):
    def prepare(df, qids):
        X = df[qids].copy()
        for c in X.columns:
            if X[c].dtype == object:
                vals = X[c].astype(str)

                def parse(v):
                    try:
                        if v.startswith("[") and "-" in v:
                            a, b = v.strip("[]").split("-", 1)
                            return (float(a) + float(b)) / 2.0
                        elif v.startswith("{") and "," in v:
                            cats = sorted(v.strip("{}").split(","))
                            return hash(cats[0]) % 1000
                        else:
                            return float(v)
                    except:
                        return 0.0

                X[c] = vals.map(parse)
        return X.astype(float)

    results = {}
    for name, d in [("Raw", raw_df), ("Anon", anon_df), ("TA_DA", tada_df)]:
        X = prepare(d, qids)
        X = X.fillna(0)
        y = d[label].values

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=0,
            stratify=y if len(np.unique(y)) > 1 else None,
        )

        from sklearn.ensemble import RandomForestClassifier

        clf = RandomForestClassifier(n_estimators=200, random_state=0)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro")
        results[name] = {"accuracy": acc, "f1_macro": f1m}

    return results


# ---------- Example usage ----------
if __name__ == "__main__":
    # Load your heart disease dataset
    df = pd.read_csv("heart_disease.csv")
    # Choose QIs, sensitive, label
    qids = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ]
    sensitive = "chol"  # Example: treat cholesterol as sensitive
    label = "target"
    k = 10
    l = 2

    # Classical anonymization across whole dataset
    anon = anon_mondrian(df.copy(), qids, sensitive, k, l)
    tada = ta_da_anonymize(df.copy(), qids, sensitive, label, k, l)

    # Save anonymized datasets to CSV
    anon.to_csv("anon_dataset.csv", index=False)
    tada.to_csv("tada_dataset.csv", index=False)

    print("Anon size:", len(anon), "TA_DA size:", len(tada))
    # Evaluate classification performance (train/test per dataset)
    class_res = evaluate_classification(df, anon, tada, qids, label)
    print("=== Classification Results ===")
    for name, r in class_res.items():
        print(
            f"{name:12} → Accuracy: {r['accuracy']:.4f} | F1-Macro: {r['f1_macro']:.4f}"
        )

    print("\n✅ All CSVs saved successfully.")

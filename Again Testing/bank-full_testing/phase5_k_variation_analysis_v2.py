# ------------------------------------------------------------
# File: phase5_k_variation_analysis_v2.py
# Purpose: For constant l, vary k and compute Accuracy & F1
#          for RAW, ANON (classical), and TA-DA (target-aware),
#          regenerating anonymizations for each k.
# Outputs:
#  - phase5_k_variation_metrics_v2.csv
#  - phase5_accuracy_vs_k_v2.png
#  - phase5_f1_vs_k_v2.png
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from collections import Counter

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# ---------- CONFIG ----------
RAW_PREPROC = "bank_preprocessed.csv"  # cleaned readable dataset (QI + sensitive + y)
ENCODED_RAW = "bank_encoded.csv"  # encoded numeric dataset (used for training tree)
sensitive_col = "default"
label_col = "y"
QI_cols = ["age", "job", "marital", "education", "balance", "housing", "loan"]

# k values to try and fixed l
k_values = [5, 10, 15, 20, 25, 30]
l_value = 3  # constant l for this analysis

# classifier for evaluation
DT_PARAMS = dict(random_state=42, max_depth=10, min_samples_leaf=5)

# ---------- UTILS ----------


def load_data():
    if not os.path.exists(RAW_PREPROC) or not os.path.exists(ENCODED_RAW):
        raise FileNotFoundError(
            f"Required files not found: {RAW_PREPROC} and {ENCODED_RAW}"
        )
    df_clean = pd.read_csv(RAW_PREPROC)  # for generalization
    df_encoded = pd.read_csv(ENCODED_RAW)  # for training partitions
    return df_clean.reset_index(drop=True), df_encoded.reset_index(drop=True)


def classical_anonymize_by_age_chunks(df_clean, k):
    """
    Simple classical anonymization:
      - sort rows by 'age'
      - cut into consecutive chunks of size k
      - generalize each chunk (numeric -> [min-max], categorical -> set)
    Returns:
      - anon_df: generalized dataframe (readable strings)
      - anon_rep: representative dataframe for modeling (numeric/categorical chosen representative)
    """
    n = len(df_clean)
    df = df_clean.copy().reset_index(drop=True)
    df_sorted = df.sort_values(by="age").reset_index(drop=True)
    groups = []
    for i in range(0, n, k):
        groups.append(df_sorted.iloc[i : i + k])

    generalized = []
    representative = []
    for g in groups:
        if g.empty:
            continue
        gen = {}
        rep = {}
        # numeric -> interval, rep = median
        for col in ["age", "balance"]:
            mn, mx = g[col].min(), g[col].max()
            gen[col] = f"[{mn}-{mx}]"
            rep[col] = float(np.median(g[col]))
        # categorical/binary -> set, rep = mode
        for col in ["job", "marital", "education", "housing", "loan"]:
            vals = list(g[col].astype(str).unique())
            gen[col] = "{" + ", ".join(vals) + "}"
            # representative: mode (most frequent)
            rep_val = g[col].mode().iloc[0] if not g[col].mode().empty else vals[0]
            rep[col] = rep_val
        # sensitive & label: keep sets; rep = mode
        gen[sensitive_col] = (
            "{" + ", ".join(map(str, sorted(g[sensitive_col].unique().tolist()))) + "}"
        )
        gen[label_col] = (
            "{" + ", ".join(map(str, sorted(g[label_col].unique().tolist()))) + "}"
        )
        rep[sensitive_col] = g[sensitive_col].mode().iloc[0]
        rep[label_col] = g[label_col].mode().iloc[0]

        # apply gen and rep to each row in g -> but for modeling we only need rep rows repeated
        for _ in range(len(g)):
            generalized.append(gen.copy())
            representative.append(rep.copy())

    anon_df = pd.DataFrame(generalized).reset_index(drop=True)
    anon_rep = pd.DataFrame(representative).reset_index(drop=True)
    return anon_df, anon_rep


def target_aware_partition_and_generalize(df_clean, df_encoded, k, l):
    """
    Perform target-aware partitioning using decision tree on encoded QIs -> y
    Then enforce l-diversity by merging leaves upward
    Finally generalize each final group to produce:
      - gen_df: generalized readable (strings)
      - rep_df: representative dataset (for modeling)
    """
    # Train decision tree on encoded QIs -> y
    X = df_encoded.drop(columns=[label_col, sensitive_col], errors="ignore")
    y = df_encoded[label_col].values
    clf = DecisionTreeClassifier(
        criterion="entropy", min_samples_leaf=k, random_state=42
    )
    clf.fit(X, y)

    # leaf assignments
    leaf_ids = clf.apply(X)
    # map each sample index to node id
    sample_node = leaf_ids.copy().astype(int)

    # Build parent map for merging (sklearn tree)
    tree = clf.tree_
    parent = {i: -1 for i in range(tree.node_count)}
    for node in range(tree.node_count):
        left = tree.children_left[node]
        right = tree.children_right[node]
        if left != -1:
            parent[left] = node
        if right != -1:
            parent[right] = node

    # start with group assignment = leaf node id
    sample_group = sample_node.copy()

    # enforce k and l by merging failing groups upward
    df_clean_sensitive = df_clean[sensitive_col].reset_index(drop=True)
    changed = True
    iteration = 0
    while True:
        iteration += 1
        groups = {}
        for idx, g in enumerate(sample_group):
            groups.setdefault(g, []).append(idx)
        failing = []
        for node_id, idxs in groups.items():
            size = len(idxs)
            distinct_s = df_clean_sensitive.iloc[idxs].nunique()
            if size < k or distinct_s < l:
                failing.append(node_id)
        if not failing:
            break
        no_change = True
        for node_id in failing:
            par = parent.get(node_id, -1)
            if par == -1:
                # if root, cannot merge further; leave as is to avoid infinite loop
                continue
            idxs = groups.get(node_id, [])
            if len(idxs) == 0:
                continue
            sample_group[idxs] = par
            no_change = False
        if no_change:
            break
        # loop again until stable or no merges possible

    # Final groups mapping: group_id -> list of indices
    final_groups = {}
    for idx, g in enumerate(sample_group):
        final_groups.setdefault(int(g), []).append(idx)

    # Now generalize each group using df_clean values
    generalized = []
    representative = []
    for gid, idxs in final_groups.items():
        group_df = df_clean.iloc[idxs]
        if group_df.empty:
            continue
        gen = {}
        rep = {}
        # numeric
        for col in ["age", "balance"]:
            mn, mx = group_df[col].min(), group_df[col].max()
            gen[col] = f"[{mn}-{mx}]"
            rep[col] = float(np.median(group_df[col]))
        # categorical/binary
        for col in ["job", "marital", "education", "housing", "loan"]:
            vals = list(group_df[col].astype(str).unique())
            gen[col] = "{" + ", ".join(vals) + "}"
            rep[col] = (
                group_df[col].mode().iloc[0]
                if not group_df[col].mode().empty
                else vals[0]
            )
        gen[sensitive_col] = (
            "{"
            + ", ".join(map(str, sorted(group_df[sensitive_col].unique().tolist())))
            + "}"
        )
        gen[label_col] = (
            "{"
            + ", ".join(map(str, sorted(group_df[label_col].unique().tolist())))
            + "}"
        )
        rep[sensitive_col] = group_df[sensitive_col].mode().iloc[0]
        rep[label_col] = group_df[label_col].mode().iloc[0]
        # for each member of the group add a generalized & representative row
        for _ in range(len(group_df)):
            generalized.append(gen.copy())
            representative.append(rep.copy())

    gen_df = pd.DataFrame(generalized).reset_index(drop=True)
    rep_df = pd.DataFrame(representative).reset_index(drop=True)
    return gen_df, rep_df


def evaluate_rep_df(rep_df):
    """
    Evaluate rep_df (representative modeling dataframe).
    Assumes rep_df contains label_col and QI columns in primitive types.
    """
    df = rep_df.copy()
    # ensure label exists
    if label_col not in df.columns:
        raise ValueError("Representative df missing label column")
    X = df.drop(columns=[label_col])
    y = df[label_col]
    # encode categorical via get_dummies
    X = pd.get_dummies(X, drop_first=False)
    # stratified split where possible
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    clf = DecisionTreeClassifier(**DT_PARAMS)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    return acc, f1


# ---------- MAIN RUN ----------


def main():
    df_clean, df_encoded = load_data()
    # Evaluate RAW once using representative = original df (for modeling)
    print("Evaluating RAW (baseline)...")
    raw_rep = df_clean.copy()  # raw representative is original values
    raw_acc, raw_f1 = evaluate_rep_df(raw_rep)

    # containers
    results = []
    for k in k_values:
        print(f"\n--- Running for k={k}, l={l_value} ---")

        # 1) Classical anonymization (ANON) using chunk-by-age
        anon_gen, anon_rep = classical_anonymize_by_age_chunks(df_clean, k)
        anon_acc, anon_f1 = evaluate_rep_df(anon_rep)

        # 2) TA-DA: target-aware partition + generalization
        tada_gen, tada_rep = target_aware_partition_and_generalize(
            df_clean, df_encoded, k, l_value
        )
        # if no groups or rep is empty fallback to raw
        if tada_rep.empty:
            tada_acc, tada_f1 = raw_acc, raw_f1
        else:
            tada_acc, tada_f1 = evaluate_rep_df(tada_rep)

        print(f"RAW: Acc={raw_acc:.4f} F1={raw_f1:.4f}")
        print(f"ANON(k={k}): Acc={anon_acc:.4f} F1={anon_f1:.4f}")
        print(f"TA-DA(k={k},l={l_value}): Acc={tada_acc:.4f} F1={tada_f1:.4f}")

        results.append(
            {
                "k": k,
                "RAW_Acc": raw_acc,
                "RAW_F1": raw_f1,
                "ANON_Acc": anon_acc,
                "ANON_F1": anon_f1,
                "TA-DA_Acc": tada_acc,
                "TA-DA_F1": tada_f1,
            }
        )

    res_df = pd.DataFrame(results)
    res_df.to_csv("phase5_k_variation_metrics_v2.csv", index=False)
    print("\nSaved metrics to phase5_k_variation_metrics_v2.csv")
    print(res_df)

    # Plot Accuracy vs k
    plt.figure(figsize=(8, 5))
    plt.plot(res_df["k"], res_df["RAW_Acc"], marker="o", label="RAW")
    plt.plot(res_df["k"], res_df["ANON_Acc"], marker="s", label="ANON")
    plt.plot(res_df["k"], res_df["TA-DA_Acc"], marker="^", label="TA-DA")
    plt.xlabel("k value")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy vs k (l={l_value})")
    plt.legend()
    plt.grid(True)
    plt.savefig("phase5_accuracy_vs_k_v2.png", dpi=300)
    plt.show()

    # Plot F1 vs k
    plt.figure(figsize=(8, 5))
    plt.plot(res_df["k"], res_df["RAW_F1"], marker="o", label="RAW")
    plt.plot(res_df["k"], res_df["ANON_F1"], marker="s", label="ANON")
    plt.plot(res_df["k"], res_df["TA-DA_F1"], marker="^", label="TA-DA")
    plt.xlabel("k value")
    plt.ylabel("F1-macro")
    plt.title(f"F1-macro vs k (l={l_value})")
    plt.legend()
    plt.grid(True)
    plt.savefig("phase5_f1_vs_k_v2.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()

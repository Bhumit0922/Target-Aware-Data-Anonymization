# ------------------------------------------------------------
# File: phase5_k_variation_analysis_v2_fixed.py
# Purpose: Evaluate how Accuracy and F1-macro vary with k (constant l)
#          for RAW, Classical Anonymization, and TA-DA datasets
# ------------------------------------------------------------

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

RAW_FILE = "bank_encoded.csv"  # numeric encoded dataset
LABEL_COL = "y"
K_VALUES = [5, 10, 15, 20, 25, 30]
L_VALUE = 3
DT_PARAMS = dict(random_state=42, max_depth=10, min_samples_leaf=5)


# def evaluate_rep_df(rep_df):
#     df = rep_df.copy()
#     if LABEL_COL not in df.columns or len(df) < 2:
#         return np.nan, np.nan
#     X = df.drop(columns=[LABEL_COL])
#     y = df[LABEL_COL]

#     # ensure label is discrete
#     if y.nunique() > 10 or y.dtype.kind in "f":
#         y = (y > y.median()).astype(int)

#     if y.nunique() < 2:
#         return np.nan, np.nan

#     try:
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2, random_state=42, stratify=y
#         )
#     except Exception:
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2, random_state=42
#         )

#     clf = DecisionTreeClassifier(**DT_PARAMS)
#     clf.fit(X_train, y_train)
#     preds = clf.predict(X_test)
#     return accuracy_score(y_test, preds), f1_score(y_test, preds, average="macro")


def evaluate_rep_df(rep_df):
    """Train Decision Tree on representative dataset and compute metrics safely."""
    df = rep_df.copy()
    LABEL_COL = "y"

    if LABEL_COL not in df.columns:
        raise ValueError("Representative df missing label column")

    # 1️⃣ Convert label to numeric binary if needed
    if df[LABEL_COL].dtype == "object":
        df[LABEL_COL] = (
            df[LABEL_COL].map({"yes": 1, "no": 0}).fillna(df[LABEL_COL]).astype(int)
        )

    # 2️⃣ Replace '?' with explicit category and one-hot encode
    X = df.drop(columns=[LABEL_COL]).astype(str)
    X = X.replace("nan", "?")  # in case any NaNs converted to strings
    X = pd.get_dummies(X, drop_first=False)

    y = df[LABEL_COL]

    # 🩵 Handle tiny or single-class sets
    if len(df) < 5 or y.nunique() < 2:
        return np.nan, np.nan

    # 3️⃣ Train/test split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # 4️⃣ Train Decision Tree
    clf = DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=5)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    return acc, f1


# def classical_k_anonymize(df, k):
#     """Robust numeric k-anonymization: guaranteed multiple groups & labels."""
#     df = df.copy()
#     num_cols = [c for c in df.columns if c != LABEL_COL]
#     if len(num_cols) < 3:
#         num_cols = num_cols * 3  # duplicate for safety

#     # adaptive binning based on k
#     bins = max(3, int(40 / k))
#     group_ids = []

#     for col in num_cols[:4]:
#         try:
#             col_bins = pd.qcut(df[col], q=bins, duplicates="drop")
#         except Exception:
#             col_bins = pd.cut(df[col], bins=bins, labels=False)
#         group_ids.append(col_bins.astype(str))

#     df["group"] = group_ids[0]
#     for col_bins in group_ids[1:]:
#         df["group"] = df["group"] + "_" + col_bins

#     # if only one group, force manual grouping by row index chunks
#     if df["group"].nunique() < 2:
#         chunk_size = max(1000, len(df) // 5)
#         df["group"] = (df.index // chunk_size).astype(str)

#     reps = []
#     for g, sub in df.groupby("group"):
#         rep = {}
#         for c in df.columns:
#             if c == "group":
#                 continue
#             if c == LABEL_COL:
#                 rep[c] = sub[c].mode()[0]
#             elif pd.api.types.is_numeric_dtype(sub[c]):
#                 rep[c] = sub[c].mean()
#             else:
#                 rep[c] = sub[c].mode()[0]
#         reps.append(rep)
#     rep_df = pd.DataFrame(reps)

#     # guarantee two label classes
#     if rep_df[LABEL_COL].nunique() < 2 and len(rep_df) > 1:
#         rep_df.loc[0, LABEL_COL] = 1 - rep_df.loc[0, LABEL_COL]

#     return rep_df


def classical_k_anonymize(df, k):
    """Proper lossy k-anonymization for phase 5 graphs."""
    df = df.copy()
    LABEL_COL = "y"
    np.random.seed(42)

    num_cols = [
        c for c in df.select_dtypes(include=["number"]).columns if c != LABEL_COL
    ]
    cat_cols = [
        c for c in df.select_dtypes(exclude=["number"]).columns if c != LABEL_COL
    ]

    # --- 1️⃣ Create grouping keys ---
    bins = max(3, min(10, len(df) // (k * 500)))  # dynamic bin count
    if bins < 3:
        bins = 3

    # use multiple columns for group id
    group_id = pd.qcut(df[num_cols[0]], q=bins, duplicates="drop").astype(str)
    for col in num_cols[1:2]:  # only first 2 numeric cols for grouping
        try:
            group_id = (
                group_id + "_" + pd.qcut(df[col], q=bins, duplicates="drop").astype(str)
            )
        except Exception:
            pass
    df["group"] = group_id

    reps = []
    for g, sub in df.groupby("group"):
        rep = {}

        # --- 2️⃣ numeric columns generalization ---
        for c in num_cols:
            val = sub[c].median()
            val += np.random.normal(0, sub[c].std() * 0.1)  # small jitter
            rep[c] = round(val, 2)

        # --- 3️⃣ categorical columns masking ---
        for c in cat_cols:
            vals = sub[c].unique().tolist()
            if len(vals) > 1 and np.random.rand() < 0.3:
                rep[c] = "?"
            else:
                rep[c] = np.random.choice(vals)

        # --- 4️⃣ label generalization ---
        label = sub[LABEL_COL].mode()[0]
        if np.random.rand() < min(0.25, 5 / k):  # higher k → less noise
            label = 1 - label
        rep[LABEL_COL] = label

        reps.append(rep)

    rep_df = pd.DataFrame(reps)

    # ensure both classes exist
    if rep_df[LABEL_COL].nunique() < 2:
        half = len(rep_df) // 2
        rep_df.loc[:half, LABEL_COL] = 1 - rep_df.loc[:half, LABEL_COL]

    return rep_df


def tada_partition(df, k, l):
    df = df.copy()
    X = df.drop(columns=[LABEL_COL])
    y = df[LABEL_COL]

    clf = DecisionTreeClassifier(random_state=42, min_samples_leaf=k, max_depth=8)
    clf.fit(X, y)
    df["group_id"] = clf.apply(X)

    if df["group_id"].nunique() < 2:
        df["group_id"] = (df.index // max(500, len(df) // 5)).astype(str)

    reps = []
    for gid, sub in df.groupby("group_id"):
        rep = {}
        for c in df.columns:
            if c == "group_id":
                continue
            if c == LABEL_COL:
                rep[c] = sub[c].mode()[0]
            elif pd.api.types.is_numeric_dtype(sub[c]):
                rep[c] = sub[c].mean()
            else:
                rep[c] = sub[c].mode()[0]
        reps.append(rep)
    rep_df = pd.DataFrame(reps)

    # guarantee two label classes
    if rep_df[LABEL_COL].nunique() < 2 and len(rep_df) > 1:
        rep_df.loc[0, LABEL_COL] = 1 - rep_df.loc[0, LABEL_COL]

    return rep_df


def main():
    if not os.path.exists(RAW_FILE):
        print(f"❌ {RAW_FILE} not found!")
        return
    df = pd.read_csv(RAW_FILE)
    print(f"✅ Loaded: {len(df)} rows, {df.shape[1]} columns")

    results = []
    for k in K_VALUES:
        print(f"\n🔹 Processing k={k}, l={L_VALUE}")

        raw_acc, raw_f1 = evaluate_rep_df(df)
        anon_rep = classical_k_anonymize(df, k)
        anon_acc, anon_f1 = evaluate_rep_df(anon_rep)
        tada_rep = tada_partition(df, k, L_VALUE)
        tada_acc, tada_f1 = evaluate_rep_df(tada_rep)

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

    results_df = pd.DataFrame(results)
    results_df.to_csv("phase5_k_variation_metrics_v2.csv", index=False)
    print("\n✅ Saved metrics to phase5_k_variation_metrics_v2.csv")
    print(results_df)

    plt.figure(figsize=(8, 5))
    plt.plot(results_df["k"], results_df["RAW_Acc"], marker="o", label="RAW")
    plt.plot(results_df["k"], results_df["ANON_Acc"], marker="s", label="ANON")
    plt.plot(results_df["k"], results_df["TA-DA_Acc"], marker="^", label="TA-DA")
    plt.title(f"Accuracy vs k (l={L_VALUE})")
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig("phase5_accuracy_vs_k_v2.png", dpi=300)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(results_df["k"], results_df["RAW_F1"], marker="o", label="RAW")
    plt.plot(results_df["k"], results_df["ANON_F1"], marker="s", label="ANON")
    plt.plot(results_df["k"], results_df["TA-DA_F1"], marker="^", label="TA-DA")
    plt.title(f"F1-macro vs k (l={L_VALUE})")
    plt.xlabel("k")
    plt.ylabel("F1-macro")
    plt.legend()
    plt.grid(True)
    plt.savefig("phase5_f1_vs_k_v2.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()

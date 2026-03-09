import os
import random
import math
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from collections import Counter

# ------------------------------
# GLOBAL CONFIG
# ------------------------------
random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)
os.makedirs("DP_outputs", exist_ok=True)

QIDS = [
    "ID",
    "Gender",
    "Ever_Married",
    "Age",
    "Graduated",
    "Profession",
    "Work_Experience",
    "Family_Size",
]
LABEL = "Segmentation"
SENSITIVE = ["Spending_Score"]

TA_K = 10
SEED = random_seed


# ------------------------------
# BASIC HELPERS
# ------------------------------
def lap_noise(scale):
    if scale <= 0:
        return 0.0
    return np.random.laplace(0, scale)


def global_randomize_numeric(vals):
    mn, mx = np.min(vals), np.max(vals)
    return [random.uniform(mn, mx) for _ in vals]


def global_randomize_categorical(vals, global_domain):
    return [random.choice(global_domain) for _ in vals]


def noisy_quantiles(arr, bins, eps):
    if bins <= 1:
        return [np.min(arr), np.max(arr)]
    q_pts = [i * 100.0 / bins for i in range(1, bins)]
    true_q = np.percentile(arr, q_pts)
    n = max(1, len(arr))
    sens = (np.max(arr) - np.min(arr)) / n
    b = sens / max(eps**0.8, 1e-8)
    noisy = [q + lap_noise(b) for q in true_q]
    cuts = (
        [np.min(arr)]
        + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
        + [np.max(arr)]
    )
    return cuts


def categorical_topk_shrink(freq_index, eps):
    m = max(1, len(freq_index))
    k = max(1, int(round(max(1, m * math.exp(-eps / 3)))))
    return list(map(str, freq_index[:k]))


# ------------------------------
# ENTROPY / INFO GAIN (Target Awareness)
# ------------------------------
def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        ent -= p * math.log2(p) if p > 0 else 0.0
    return ent


def info_gain(parent_labels, left_labels, right_labels):
    n = len(parent_labels)
    if n == 0:
        return 0.0
    H_parent = entropy(parent_labels)
    H_left = entropy(left_labels)
    H_right = entropy(right_labels)
    n_left, n_right = len(left_labels), len(right_labels)
    H_after = (n_left / n) * H_left + (n_right / n) * H_right
    return H_parent - H_after


# ------------------------------
# DP Exponential Mechanism
# ------------------------------
def exponential_mechanism(candidates, utilities, eps, delta_u):
    if len(candidates) == 0:
        return None
    scaled = [(eps * u) / (2.0 * delta_u if delta_u > 0 else 1e-8) for u in utilities]
    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]
    r = random.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += p
        if r <= cum:
            return candidates[i]
    return candidates[-1]


# ------------------------------
# Target-Aware DP Partitioning (TA-DA)
# ------------------------------
def build_tada_groups_dp(df, qids, label, k=TA_K, eps_split=0.5):
    groups = []
    is_numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in qids}

    def make_candidates(subframe, col, lab_vals):
        if len(subframe) == 0:
            return None
        if is_numeric[col]:
            split_val = np.median(subframe[col].astype(float).values)
            left_mask = subframe[col].astype(float).values <= split_val
            right_mask = subframe[col].astype(float).values > split_val
        else:
            try:
                mode_val = subframe[col].mode().iloc[0]
            except Exception:
                mode_val = str(subframe[col].iloc[0])
            left_mask = subframe[col].astype(str).values == str(mode_val)
            right_mask = subframe[col].astype(str).values != str(mode_val)
        left_labels = lab_vals[left_mask]
        right_labels = lab_vals[right_mask]
        util = info_gain(lab_vals, left_labels, right_labels)
        descriptor = (
            (col, "num", float(split_val))
            if is_numeric[col]
            else (col, "cat", str(mode_val))
        )
        return descriptor, left_mask, right_mask, util

    def split_node(subframe):
        n = len(subframe)
        if n <= k or n == 0:
            groups.append(subframe)
            return
        lab_vals = subframe[label].astype(str).values
        candidates, utilities = [], []
        for col in qids:
            cand = make_candidates(subframe, col, lab_vals)
            if cand is None:
                continue
            descriptor, left_mask, right_mask, util = cand
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            candidates.append((descriptor, left_mask, right_mask))
            utilities.append(util)
        if len(candidates) == 0:
            groups.append(subframe)
            return
        delta_u = 1.0 / max(1, n)
        chosen = exponential_mechanism(candidates, utilities, eps_split, delta_u)
        if chosen is None:
            groups.append(subframe)
            return
        descriptor, left_mask, right_mask = chosen
        left_df = subframe[left_mask].copy()
        right_df = subframe[right_mask].copy()
        if len(left_df) == 0 or len(right_df) == 0:
            groups.append(subframe)
            return
        split_node(left_df)
        split_node(right_df)

    split_node(df)
    return groups


# ------------------------------
# LOAD DATA
# ------------------------------
df = pd.read_csv("Test.csv")
for c in QIDS:
    if c in df.columns and pd.api.types.is_integer_dtype(df[c]):
        df[c] = df[c].astype(float)
df = df.dropna(
    subset=[c for c in QIDS if c in df.columns] + SENSITIVE + [LABEL]
).reset_index(drop=True)

global_domains = {
    c: list(df[c].astype(str).unique())
    for c in QIDS
    if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
}


# ------------------------------
# EXPLAIN ε TO USER
# ------------------------------
print("\n===============================================")
print("💡 Differential Privacy (E - Epsilon) Selection")
print("-----------------------------------------------")
print("→ E controls the trade-off between Privacy and Accuracy:")
print("   - Low E (e.g., 0.01): Strong privacy Yes but lower model accuracy NO")
print("   - High E (e.g., 1.0): Weaker privacy NO but higher model accuracy YES")
print("   - Recommended range: 0 ≤ E ≤ 1.05")
print("===============================================\n")

# Get epsilon from user
while True:
    try:
        eps = float(input("Enter ε (privacy budget, between 0 and 1.05): "))
        if 0 <= eps <= 1.05:
            break
        else:
            print(" Please enter a value within 0 ≤ ε ≤ 1.05.")
    except ValueError:
        print(" Invalid input. Please enter a numeric value between 0 and 1.05.")

print(f"\nYou selected ε = {eps:.2f}")
print("→ Building Target-Aware Differentially Private Model...\n")


# ------------------------------
# BASELINE MODEL
# ------------------------------
def evaluate_raw(df_local):
    enc = df_local.copy()
    for c in enc.columns:
        if not pd.api.types.is_numeric_dtype(enc[c]):
            le = LabelEncoder()
            enc[c] = le.fit_transform(enc[c].astype(str))
    X = enc[QIDS]
    y = enc[LABEL].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=SEED
    )
    clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


raw_acc, raw_f1 = evaluate_raw(df)
print(f"Raw Accuracy = {raw_acc:.4f}, Raw F1 = {raw_f1:.4f}")

# ------------------------------
# RUN FOR USER'S EPSILON
# ------------------------------
df_dp = df.copy()
eps_split = max(1e-6, eps / 2.0)
tada_groups = build_tada_groups_dp(df, QIDS, LABEL, k=TA_K, eps_split=eps_split)
print(f"Built {len(tada_groups)} TA-DA groups with DP (ε_split={eps_split:.4f})")

if eps <= 0.1:
    for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
        df_dp[num] = global_randomize_numeric(df[num].values)
    for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
        df_dp[cat] = global_randomize_categorical(
            df[cat].values, global_domains.get(cat, [])
        )

elif eps <= 1.0:
    for group in tada_groups:
        idx = group.index
        for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
            arr = group[num].astype(float).values
            if len(arr) == 0:
                continue
            jitter_fraction = 1.0 / max(0.2, eps)
            mids = [
                np.mean(arr)
                + np.random.uniform(-jitter_fraction, jitter_fraction)
                * (arr.max() - arr.min() if arr.max() != arr.min() else 1.0)
                for _ in arr
            ]
            df_dp.loc[idx, num] = np.array(mids, dtype=float)
        for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
            mode = (
                group[cat].mode().iloc[0]
                if not group[cat].mode().empty
                else global_domains.get(cat, [None])[0]
            )
            reps = [
                (
                    mode
                    if random.random() < 0.6
                    else random.choice(global_domains.get(cat, [mode]))
                )
                for _ in idx
            ]
            df_dp.loc[idx, cat] = reps

else:
    for group in tada_groups:
        idx = group.index
        for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
            arr = group[num].astype(float).values
            if len(arr) == 0:
                continue
            bins = int(min(30, max(2, round(1 + eps * 2))))
            cuts = noisy_quantiles(arr, bins, eps)
            mids = []
            for v in arr:
                pos = np.searchsorted(cuts, v, side="right") - 1
                pos = max(0, min(pos, len(cuts) - 2))
                l, h = cuts[pos], cuts[pos + 1]
                mids.append((l + h) / 2.0)
            df_dp.loc[idx, num] = np.array(mids, dtype=float)
        for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
            freq_idx = group[cat].value_counts().index
            topk = categorical_topk_shrink(freq_idx, eps)
            reps = [
                topk[0] if random.random() < 0.8 else random.choice(topk) for _ in idx
            ]
            df_dp.loc[idx, cat] = reps

# ------------------------------
# Evaluate for user epsilon
# ------------------------------
enc = df_dp.copy()
for c in enc.columns:
    if not pd.api.types.is_numeric_dtype(enc[c]):
        le = LabelEncoder()
        enc[c] = le.fit_transform(enc[c].astype(str))
X = enc[QIDS]
y = enc[LABEL].astype(str)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, stratify=y, test_size=0.3, random_state=SEED
)
clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
acc = accuracy_score(yte, pred)
f1 = f1_score(yte, pred, average="macro")

print(f"\n✅ DP Model Results for ε={eps:.2f}:")
print(f"Accuracy = {acc:.4f}, F1-score = {f1:.4f}")
print("\nResult saved as: DP_outputs/dp_single_eps.csv")
df_dp.to_csv("DP_outputs/dp_single_eps.csv", index=False)

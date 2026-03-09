import os, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier as DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# ------------------------------
# CONFIGURATION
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
EPS_GRID = [0.01, 0.05, 0.1, 0.5, 0.75, 1.05]
TA_K = 10
SEED = random_seed


# ------------------------------
# BASIC HELPERS
# ------------------------------
def lap_noise(scale):
    return np.random.laplace(0, scale) if scale > 0 else 0.0


def global_randomize_numeric(vals):
    mn, mx = np.min(vals), np.max(vals)
    return [random.uniform(mn, mx) for _ in vals]


def global_randomize_categorical(vals, dom):
    return [random.choice(dom) for _ in vals]


# ------------------------------
# ENTROPY / INFO GAIN
# ------------------------------
def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def info_gain(parent, left, right):
    n = len(parent)
    if n == 0:
        return 0.0
    return (
        entropy(parent)
        - (len(left) / n) * entropy(left)
        - (len(right) / n) * entropy(right)
    )


# ------------------------------
# EXPONENTIAL MECHANISM
# ------------------------------
def exponential_mechanism(cands, utils, eps, delta_u):
    if not cands:
        return None
    scaled = [(eps * u) / (2.0 * delta_u if delta_u > 0 else 1e-8) for u in utils]
    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    probs = np.array(exps) / sum(exps)
    return random.choices(cands, probs)[0]


# ------------------------------
# BUILD TA-DA GROUPS
# ------------------------------
def build_tada_groups_dp(df, qids, label, k=TA_K, eps_split=0.5):
    groups = []
    is_num = {c: pd.api.types.is_numeric_dtype(df[c]) for c in qids}

    def make_candidates(sf, col, lab):
        if len(sf) == 0:
            return None
        if is_num[col]:
            split = np.median(sf[col])
            lm = sf[col] <= split
            rm = sf[col] > split
        else:
            mode = (
                sf[col].mode().iloc[0]
                if not sf[col].mode().empty
                else str(sf[col].iloc[0])
            )
            lm = sf[col] == mode
            rm = sf[col] != mode
        util = info_gain(lab, lab[lm], lab[rm])
        desc = (col, "num", float(split)) if is_num[col] else (col, "cat", str(mode))
        return desc, lm, rm, util

    def split_node(sf):
        n = len(sf)
        if n <= k or n == 0:
            groups.append(sf)
            return
        lab = sf[label].astype(str).values
        cands, utils = [], []
        for c in qids:
            cand = make_candidates(sf, c, lab)
            if not cand:
                continue
            desc, lm, rm, util = cand
            if lm.sum() == 0 or rm.sum() == 0:
                continue
            cands.append((desc, lm, rm))
            utils.append(util)
        if not cands:
            groups.append(sf)
            return
        delta_u = 1.0 / max(1, n)
        chosen = exponential_mechanism(cands, utils, eps_split, delta_u)
        desc, lm, rm = chosen
        ldf, rdf = sf[lm].copy(), sf[rm].copy()
        if len(ldf) == 0 or len(rdf) == 0:
            groups.append(sf)
            return
        split_node(ldf)
        split_node(rdf)

    split_node(df)
    return groups


# ------------------------------
# LOAD DATA
# ------------------------------
df = pd.read_csv("Train.csv")
for c in QIDS:
    if c in df.columns and pd.api.types.is_integer_dtype(df[c]):
        df[c] = df[c].astype(float)
df = df.dropna(subset=QIDS + SENSITIVE + [LABEL]).reset_index(drop=True)
domains = {
    c: list(df[c].astype(str).unique())
    for c in QIDS
    if not pd.api.types.is_numeric_dtype(df[c])
}


# ------------------------------
# BASELINE ACCURACY
# ------------------------------
def evaluate_raw(df_):
    enc = df_.copy()
    for c in enc.columns:
        if not pd.api.types.is_numeric_dtype(enc[c]):
            le = LabelEncoder()
            enc[c] = le.fit_transform(enc[c].astype(str))
    X, y = enc[QIDS], enc[LABEL].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=SEED
    )
    clf = DecisionTreeClassifier(n_estimators=200, max_depth=15, random_state=SEED)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


raw_acc, raw_f1 = evaluate_raw(df)
print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")


# ------------------------------
# PRIVACY METRICS
# ------------------------------
def group_size_stats(groups):
    sz = [len(g) for g in groups]
    return {
        "count": len(sz),
        "min": min(sz),
        "median": np.median(sz),
        "mean": np.mean(sz),
        "pct_small": sum(s < TA_K for s in sz) / len(sz),
    }


def compute_privacy_metrics(df_orig, df_dp, groups):
    return group_size_stats(groups)


# ------------------------------
# MAIN DP LOOP
# ------------------------------
res_priv = []
for eps in EPS_GRID:
    print(f"\n--- ε={eps} ---")
    df_dp = df.copy()
    k_run = max(2, int(round(TA_K * (1.0 - min(eps, 0.9)))))
    eps_split = max(1e-6, eps / 2.0)
    groups = build_tada_groups_dp(df, QIDS, LABEL, k=k_run, eps_split=eps_split)
    # simple numeric noise
    for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
        sens = df[num].max() - df[num].min()
        df_dp[num] += np.random.laplace(0, sens / max(eps, 1e-8), size=len(df))
    priv = compute_privacy_metrics(df, df_dp, groups)
    priv["epsilon"] = eps
    res_priv.append(priv)
    print(f"Groups={priv['count']}, Mean k={priv['mean']:.2f}")

# Save
df_priv = pd.DataFrame(res_priv)
df_priv.to_csv("DP_outputs/DP_privacy_metrics.csv", index=False)
print("\n✅ Saved: DP_outputs/DP_privacy_metrics.csv")

# ==============================================================
# GREEN CURVE: PRIVACY (Effective k) vs ε
# ==============================================================
df_priv["norm_mean"] = df_priv["mean"] / df_priv["mean"].max()

# --- Normalized curve (0–1) ---
plt.figure(figsize=(8, 5))
plt.plot(
    df_priv["epsilon"],
    df_priv["norm_mean"],
    "g-^",
    linewidth=3,
    markersize=8,
    label="Normalized Group Size (Effective k)",
)
plt.xlabel("ε (Privacy Budget)", fontsize=12)
plt.ylabel("Normalized Effective k (0–1)", fontsize=12)
plt.title("Privacy vs ε — Effective k (Anonymity Strength)", fontsize=13)
plt.grid(True, linestyle=":")
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

# --- Actual mean group size ---
plt.figure(figsize=(8, 5))
plt.plot(
    df_priv["epsilon"],
    df_priv["mean"],
    "go-",
    linewidth=3,
    markersize=8,
    label="Mean Group Size (Effective k)",
)
plt.xlabel("ε (Privacy Budget)", fontsize=12)
plt.ylabel("Average Group Size (Effective k)", fontsize=12)
plt.title("Effective k vs ε (Privacy Degradation Trend)", fontsize=13)
plt.grid(True, linestyle=":")
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

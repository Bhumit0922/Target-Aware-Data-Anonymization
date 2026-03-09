# import os
# import random
# import math
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier as DecisionTreeClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# import matplotlib.pyplot as plt
# from collections import Counter

# # ------------------------------
# # GLOBAL CONFIG
# # ------------------------------
# random_seed = 42
# random.seed(random_seed)
# np.random.seed(random_seed)
# os.makedirs("DP_outputs", exist_ok=True)

# QIDS = [
#     "ID",
#     "Gender",
#     "Ever_Married",
#     "Age",
#     "Graduated",
#     "Profession",
#     "Work_Experience",
#     "Family_Size",
# ]
# LABEL = "Segmentation"
# SENSITIVE = ["Spending_Score"]
# EPS_GRID = [0.01, 0.05, 0.1, 0.5, 0.75, 1.05]
# EPS_GRID = [e for e in EPS_GRID if e <= 1.2]
# TA_K = 10
# SEED = random_seed


# # ------------------------------
# # BASIC HELPERS
# # ------------------------------
# def lap_noise(scale):
#     if scale <= 0:
#         return 0.0
#     return np.random.laplace(0, scale)


# def global_randomize_numeric(vals):
#     mn, mx = np.min(vals), np.max(vals)
#     return [random.uniform(mn, mx) for _ in vals]


# def global_randomize_categorical(vals, global_domain):
#     return [random.choice(global_domain) for _ in vals]


# def noisy_quantiles(arr, bins, eps):
#     if bins <= 1:
#         return [np.min(arr), np.max(arr)]
#     q_pts = [i * 100.0 / bins for i in range(1, bins)]
#     true_q = np.percentile(arr, q_pts)
#     n = max(1, len(arr))
#     sens = (np.max(arr) - np.min(arr)) / n
#     b = sens / max(eps**0.8, 1e-8)
#     noisy = [q + lap_noise(b) for q in true_q]
#     cuts = (
#         [np.min(arr)]
#         + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
#         + [np.max(arr)]
#     )
#     return cuts


# def categorical_topk_shrink(freq_index, eps):
#     m = max(1, len(freq_index))
#     k = max(1, int(round(max(1, m * math.exp(-eps / 3)))))
#     return list(map(str, freq_index[:k]))


# # ------------------------------
# # ENTROPY / INFO GAIN
# # ------------------------------
# def entropy(labels):
#     n = len(labels)
#     if n == 0:
#         return 0.0
#     counts = Counter(labels)
#     ent = 0.0
#     for cnt in counts.values():
#         p = cnt / n
#         ent -= p * math.log2(p) if p > 0 else 0.0
#     return ent


# def info_gain(parent_labels, left_labels, right_labels):
#     n = len(parent_labels)
#     if n == 0:
#         return 0.0
#     H_parent = entropy(parent_labels)
#     H_left = entropy(left_labels)
#     H_right = entropy(right_labels)
#     n_left, n_right = len(left_labels), len(right_labels)
#     H_after = (n_left / n) * H_left + (n_right / n) * H_right
#     return H_parent - H_after


# # ------------------------------
# # EXPONENTIAL MECHANISM
# # ------------------------------
# def exponential_mechanism(candidates, utilities, eps, delta_u):
#     if len(candidates) == 0:
#         return None
#     scaled = [(eps * u) / (2.0 * delta_u if delta_u > 0 else 1e-8) for u in utilities]
#     max_s = max(scaled)
#     exps = [math.exp(s - max_s) for s in scaled]
#     total = sum(exps)
#     probs = [e / total for e in exps]
#     r = random.random()
#     cum = 0.0
#     for i, p in enumerate(probs):
#         cum += p
#         if r <= cum:
#             return candidates[i]
#     return candidates[-1]


# # ------------------------------
# # BUILD TA-DA GROUPS (DP + Target-Aware)
# # ------------------------------
# def build_tada_groups_dp(df, qids, label, k=TA_K, eps_split=0.5):
#     groups = []
#     is_numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in qids}

#     def make_candidates(subframe, col, lab_vals):
#         if len(subframe) == 0:
#             return None
#         if is_numeric[col]:
#             split_val = np.median(subframe[col].astype(float).values)
#             left_mask = subframe[col].astype(float).values <= split_val
#             right_mask = subframe[col].astype(float).values > split_val
#         else:
#             try:
#                 mode_val = subframe[col].mode().iloc[0]
#             except Exception:
#                 mode_val = str(subframe[col].iloc[0])
#             left_mask = subframe[col].astype(str).values == str(mode_val)
#             right_mask = subframe[col].astype(str).values != str(mode_val)

#         left_labels, right_labels = lab_vals[left_mask], lab_vals[right_mask]
#         util = info_gain(lab_vals, left_labels, right_labels)
#         descriptor = (
#             (col, "num", float(split_val))
#             if is_numeric[col]
#             else (col, "cat", str(mode_val))
#         )
#         return descriptor, left_mask, right_mask, util

#     def split_node(subframe, depth=0):
#         n = len(subframe)
#         if n <= k or n == 0:
#             groups.append(subframe)
#             return
#         lab_vals = subframe[label].astype(str).values
#         candidates, utilities = [], []
#         for col in qids:
#             cand = make_candidates(subframe, col, lab_vals)
#             if cand is None:
#                 continue
#             descriptor, left_mask, right_mask, util = cand
#             if left_mask.sum() == 0 or right_mask.sum() == 0:
#                 continue
#             candidates.append((descriptor, left_mask, right_mask))
#             utilities.append(util)
#         if len(candidates) == 0:
#             groups.append(subframe)
#             return
#         delta_u = 1.0 / max(1, n)
#         chosen = exponential_mechanism(candidates, utilities, eps_split, delta_u)
#         if chosen is None:
#             groups.append(subframe)
#             return
#         descriptor, left_mask, right_mask = chosen
#         left_df, right_df = subframe[left_mask].copy(), subframe[right_mask].copy()
#         if len(left_df) == 0 or len(right_df) == 0:
#             groups.append(subframe)
#             return
#         split_node(left_df, depth + 1)
#         split_node(right_df, depth + 1)

#     split_node(df)
#     return groups


# # ------------------------------
# # LOAD DATA
# # ------------------------------
# df = pd.read_csv("Train.csv")
# for c in QIDS:
#     if c in df.columns and pd.api.types.is_integer_dtype(df[c]):
#         df[c] = df[c].astype(float)
# df = df.dropna(
#     subset=[c for c in QIDS if c in df.columns] + SENSITIVE + [LABEL]
# ).reset_index(drop=True)
# global_domains = {
#     c: list(df[c].astype(str).unique())
#     for c in QIDS
#     if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
# }


# # ------------------------------
# # BASELINE ACCURACY
# # ------------------------------
# def evaluate_raw(df_local):
#     enc = df_local.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = DecisionTreeClassifier(n_estimators=200, max_depth=15, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


# raw_acc, raw_f1 = evaluate_raw(df)
# print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")


# # ------------------------------
# # PRIVACY METRIC FUNCTIONS
# # ------------------------------
# def group_size_stats(groups):
#     sizes = [len(g) for g in groups]
#     if len(sizes) == 0:
#         return {"count": 0, "min": 0, "median": 0, "mean": 0, "pct_small": 0}
#     mean, median, pct_small = (
#         np.mean(sizes),
#         np.median(sizes),
#         sum(1 for s in sizes if s < TA_K) / len(sizes),
#     )
#     return {
#         "count": len(sizes),
#         "min": min(sizes),
#         "median": median,
#         "mean": mean,
#         "pct_small": pct_small,
#     }


# def uniqueness_risk_on_qids(df_orig, df_anonymized, qids):
#     tup_counts_dp = (
#         df_anonymized[qids]
#         .astype(str)
#         .apply(lambda r: "_".join(r.values), axis=1)
#         .value_counts()
#     )
#     dp_keys = (
#         df_anonymized[qids].astype(str).apply(lambda r: "_".join(r.values), axis=1)
#     )
#     unique_in_dp = (dp_keys.map(tup_counts_dp) == 1).mean()
#     orig_keys = (
#         df_orig[qids]
#         .astype(str)
#         .apply(lambda r: "_".join(r.values), axis=1)
#         .value_counts()
#     )
#     link_counts = dp_keys.map(lambda k: orig_keys.get(k, 0))
#     unique_linkable = (link_counts == 1).mean()
#     return {"unique_in_dp": unique_in_dp, "unique_linkable": unique_linkable}


# def emd_discrete(p_counts, q_counts):
#     keys = sorted(set(list(p_counts.keys()) + list(q_counts.keys())))
#     p, q = [p_counts.get(k, 0) for k in keys], [q_counts.get(k, 0) for k in keys]
#     p, q = np.array(p) / sum(p), np.array(q) / sum(q)
#     emd = np.sum(np.abs(np.cumsum(p) - np.cumsum(q))) / len(keys)
#     return emd


# def compute_t_closeness_stats(df_orig, groups, sensitive):
#     global_counts = df_orig[sensitive].astype(str).value_counts().to_dict()
#     emds, entropies = [], []
#     for g in groups:
#         if len(g) == 0:
#             continue
#         grp_counts = g[sensitive].astype(str).value_counts().to_dict()
#         emds.append(emd_discrete(grp_counts, global_counts))
#         probs = np.array(list(grp_counts.values())) / sum(grp_counts.values())
#         entropies.append(-np.sum([p * math.log2(p) for p in probs if p > 0]))
#     return {
#         "avg_emd": np.mean(emds),
#         "max_emd": max(emds),
#         "avg_entropy": np.mean(entropies),
#     }


# def sensitive_topk_exposure(groups, sensitive, threshold=0.6):
#     exposures = []
#     for g in groups:
#         if len(g) == 0:
#             continue
#         vc = g[sensitive].astype(str).value_counts(normalize=True)
#         exposures.append(vc.iloc[0] if not vc.empty else 0)
#     exposures = np.array(exposures)
#     return {
#         "pct_groups_high_exposure": (exposures > threshold).mean(),
#         "median_top_frac": np.median(exposures),
#     }


# def compute_privacy_metrics_per_eps(df_orig, df_dp, tada_groups, qids, sensitive):
#     gs = group_size_stats(tada_groups)
#     uniq = uniqueness_risk_on_qids(df_orig, df_dp, qids)
#     tclose = compute_t_closeness_stats(df_orig, tada_groups, sensitive)
#     expose = sensitive_topk_exposure(tada_groups, sensitive)
#     return {**gs, **uniq, **tclose, **expose}


# # ------------------------------
# # MAIN DP LOOP
# # ------------------------------
# results, results_privacy = [], []

# for eps in EPS_GRID:
#     print(f"\n--- ε = {eps:.2f} ---")
#     df_dp = df.copy()
#     eps_split = max(1e-6, eps / 2.0)
#     tada_groups = build_tada_groups_dp(df, QIDS, LABEL, k=TA_K, eps_split=eps_split)
#     print(f"Built {len(tada_groups)} TA-DA groups (DP Target-Aware)")

#     # --- Apply perturbation based on epsilon ---
#     if eps <= 0.1:
#         for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[num] = global_randomize_numeric(df[num].values)
#         for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[cat] = global_randomize_categorical(
#                 df[cat].values, global_domains.get(cat, [])
#             )
#     elif eps <= 1.0:
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 jitter_fraction = 1.0 / max(0.2, eps)
#                 mids = [
#                     np.mean(arr)
#                     + np.random.uniform(-jitter_fraction, jitter_fraction)
#                     * (arr.max() - arr.min() or 1.0)
#                     for _ in arr
#                 ]
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 mode = (
#                     group[cat].mode().iloc[0]
#                     if not group[cat].mode().empty
#                     else global_domains.get(cat, [None])[0]
#                 )
#                 reps = [
#                     (
#                         mode
#                         if random.random() < 0.6
#                         else random.choice(global_domains.get(cat, [mode]))
#                     )
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps
#     else:
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 bins = int(min(30, max(2, round(1 + eps * 2))))
#                 cuts = noisy_quantiles(arr, bins, eps)
#                 mids = []
#                 for v in arr:
#                     pos = np.searchsorted(cuts, v, side="right") - 1
#                     pos = max(0, min(pos, len(cuts) - 2))
#                     l, h = cuts[pos], cuts[pos + 1]
#                     mids.append((l + h) / 2)
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 freq_idx = group[cat].value_counts().index
#                 topk = categorical_topk_shrink(freq_idx, eps)
#                 reps = [
#                     topk[0] if random.random() < 0.8 else random.choice(topk)
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps

#     # --- Evaluate Utility ---
#     enc = df_dp.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = DecisionTreeClassifier(n_estimators=200, max_depth=10, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
#     results.append((eps, acc, f1))
#     print(f"Accuracy={acc:.4f}, F1={f1:.4f}")

#     # --- Compute Privacy Metrics ---
#     priv = compute_privacy_metrics_per_eps(df, df_dp, tada_groups, QIDS, SENSITIVE[0])
#     priv["epsilon"] = eps
#     results_privacy.append(priv)
#     print(f"Privacy metrics: {priv}")

#     df_dp.to_csv(f"DP_outputs/dp_eps_{eps:.2f}.csv", index=False)

# # ------------------------------
# # SAVE RESULTS
# # ------------------------------
# df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
# df_priv = pd.DataFrame(results_privacy)
# df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
# df_priv.to_csv("DP_outputs/DP_privacy_metrics.csv", index=False)
# print("\n✅ Saved: DP_outputs/DP_summary.csv and DP_outputs/DP_privacy_metrics.csv")

# # ------------------------------
# # PLOTS
# # ------------------------------
# # ------------------------------
# # FIXED PLOTS
# # ------------------------------

# # --- Utility Plot ---
# plt.figure(figsize=(9, 5))
# plt.plot(df_res["epsilon"], df_res["accuracy"], "o-", label="Accuracy")
# plt.plot(df_res["epsilon"], df_res["f1_macro"], "x-", label="F1-macro")
# plt.xlabel("ε (Privacy Budget)")
# plt.ylabel("Performance")
# plt.title("Utility vs ε (DP + Target-Aware TA-DA)")
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()

# # --- Privacy Plot ---
# plt.figure(figsize=(9, 5))
# plt.plot(
#     df_priv["epsilon"], df_priv["unique_linkable"], "r-o", label="Linkability Risk"
# )
# plt.plot(df_priv["epsilon"], df_priv["avg_emd"], "b-x", label="Avg EMD (t-closeness)")
# plt.plot(
#     df_priv["epsilon"],
#     df_priv["mean"] / df_priv["mean"].max(),
#     "g-^",
#     label="Normalized Group Size",
# )
# plt.xlabel("ε (Privacy Budget)")
# plt.ylabel("Privacy Metric (normalized)")
# plt.title("Privacy degradation as ε increases")
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()


# ==============================================================
# Differential Privacy + Target-Aware TA-DA (Final Version)
# Includes: amplified epsilon dependence + bug fix + privacy metrics
# ==============================================================

# import os
# import random
# import math
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier as DecisionTreeClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# import matplotlib.pyplot as plt
# from collections import Counter

# # ------------------------------
# # GLOBAL CONFIG
# # ------------------------------
# random_seed = 42
# random.seed(random_seed)
# np.random.seed(random_seed)
# os.makedirs("DP_outputs", exist_ok=True)

# QIDS = [
#     "ID",
#     "Gender",
#     "Ever_Married",
#     "Age",
#     "Graduated",
#     "Profession",
#     "Work_Experience",
#     "Family_Size",
# ]
# LABEL = "Segmentation"
# SENSITIVE = ["Spending_Score"]
# EPS_GRID = [0.01, 0.05, 0.1, 0.5, 0.75, 1.05]
# TA_K = 10
# SEED = random_seed


# # ------------------------------
# # BASIC HELPERS
# # ------------------------------
# def lap_noise(scale):
#     if scale <= 0:
#         return 0.0
#     return np.random.laplace(0, scale)


# def global_randomize_numeric(vals):
#     mn, mx = np.min(vals), np.max(vals)
#     return [random.uniform(mn, mx) for _ in vals]


# def global_randomize_categorical(vals, global_domain):
#     return [random.choice(global_domain) for _ in vals]


# def noisy_quantiles(arr, bins, eps):
#     if bins <= 1:
#         return [np.min(arr), np.max(arr)]
#     q_pts = [i * 100.0 / bins for i in range(1, bins)]
#     true_q = np.percentile(arr, q_pts)
#     n = max(1, len(arr))
#     sens = (np.max(arr) - np.min(arr)) / n
#     b = sens / max(eps**0.8, 1e-8)
#     noisy = [q + lap_noise(b) for q in true_q]
#     cuts = (
#         [np.min(arr)]
#         + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
#         + [np.max(arr)]
#     )
#     return cuts


# def categorical_topk_shrink(freq_index, eps):
#     m = max(1, len(freq_index))
#     k = max(1, int(round(max(1, m * math.exp(-eps / 3)))))
#     return list(map(str, freq_index[:k]))


# # ------------------------------
# # ENTROPY / INFO GAIN
# # ------------------------------
# def entropy(labels):
#     n = len(labels)
#     if n == 0:
#         return 0.0
#     counts = Counter(labels)
#     ent = 0.0
#     for cnt in counts.values():
#         p = cnt / n
#         ent -= p * math.log2(p) if p > 0 else 0.0
#     return ent


# def info_gain(parent_labels, left_labels, right_labels):
#     n = len(parent_labels)
#     if n == 0:
#         return 0.0
#     H_parent = entropy(parent_labels)
#     H_left = entropy(left_labels)
#     H_right = entropy(right_labels)
#     n_left, n_right = len(left_labels), len(right_labels)
#     H_after = (n_left / n) * H_left + (n_right / n) * H_right
#     return H_parent - H_after


# # ------------------------------
# # EXPONENTIAL MECHANISM
# # ------------------------------
# def exponential_mechanism(candidates, utilities, eps, delta_u):
#     if len(candidates) == 0:
#         return None
#     scaled = [(eps * u) / (2.0 * delta_u if delta_u > 0 else 1e-8) for u in utilities]
#     max_s = max(scaled)
#     exps = [math.exp(s - max_s) for s in scaled]
#     total = sum(exps)
#     probs = [e / total for e in exps]
#     r = random.random()
#     cum = 0.0
#     for i, p in enumerate(probs):
#         cum += p
#         if r <= cum:
#             return candidates[i]
#     return candidates[-1]


# # ------------------------------
# # BUILD TA-DA GROUPS (DP + Target-Aware)
# # ------------------------------
# def build_tada_groups_dp(df, qids, label, k=TA_K, eps_split=0.5):
#     groups = []
#     is_numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in qids}

#     def make_candidates(subframe, col, lab_vals):
#         if len(subframe) == 0:
#             return None
#         if is_numeric[col]:
#             split_val = np.median(subframe[col].astype(float).values)
#             left_mask = subframe[col].astype(float).values <= split_val
#             right_mask = subframe[col].astype(float).values > split_val
#         else:
#             try:
#                 mode_val = subframe[col].mode().iloc[0]
#             except Exception:
#                 mode_val = str(subframe[col].iloc[0])
#             left_mask = subframe[col].astype(str).values == str(mode_val)
#             right_mask = subframe[col].astype(str).values != str(mode_val)

#         left_labels, right_labels = lab_vals[left_mask], lab_vals[right_mask]
#         util = info_gain(lab_vals, left_labels, right_labels)
#         descriptor = (
#             (col, "num", float(split_val))
#             if is_numeric[col]
#             else (col, "cat", str(mode_val))
#         )
#         return descriptor, left_mask, right_mask, util

#     def split_node(subframe, depth=0):
#         n = len(subframe)
#         if n <= k or n == 0:
#             groups.append(subframe)
#             return
#         lab_vals = subframe[label].astype(str).values
#         candidates, utilities = [], []
#         for col in qids:
#             cand = make_candidates(subframe, col, lab_vals)
#             if cand is None:
#                 continue
#             descriptor, left_mask, right_mask, util = cand
#             if left_mask.sum() == 0 or right_mask.sum() == 0:
#                 continue
#             candidates.append((descriptor, left_mask, right_mask))
#             utilities.append(util)
#         if len(candidates) == 0:
#             groups.append(subframe)
#             return
#         delta_u = 1.0 / max(1, n)
#         chosen = exponential_mechanism(candidates, utilities, eps_split, delta_u)
#         if chosen is None:
#             groups.append(subframe)
#             return
#         descriptor, left_mask, right_mask = chosen
#         left_df, right_df = subframe[left_mask].copy(), subframe[right_mask].copy()
#         if len(left_df) == 0 or len(right_df) == 0:
#             groups.append(subframe)
#             return
#         split_node(left_df, depth + 1)
#         split_node(right_df, depth + 1)

#     split_node(df)
#     return groups


# # ------------------------------
# # LOAD DATA
# # ------------------------------
# df = pd.read_csv("Train.csv")
# for c in QIDS:
#     if c in df.columns and pd.api.types.is_integer_dtype(df[c]):
#         df[c] = df[c].astype(float)
# df = df.dropna(
#     subset=[c for c in QIDS if c in df.columns] + SENSITIVE + [LABEL]
# ).reset_index(drop=True)
# global_domains = {
#     c: list(df[c].astype(str).unique())
#     for c in QIDS
#     if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
# }


# # ------------------------------
# # BASELINE ACCURACY
# # ------------------------------
# def evaluate_raw(df_local):
#     enc = df_local.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = DecisionTreeClassifier(n_estimators=200, max_depth=15, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


# raw_acc, raw_f1 = evaluate_raw(df)
# print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")


# # ------------------------------
# # PRIVACY METRIC FUNCTIONS
# # ------------------------------
# def group_size_stats(groups):
#     sizes = [len(g) for g in groups]
#     if len(sizes) == 0:
#         return {"count": 0, "min": 0, "median": 0, "mean": 0, "pct_small": 0}
#     mean, median, pct_small = (
#         np.mean(sizes),
#         np.median(sizes),
#         sum(1 for s in sizes if s < TA_K) / len(sizes),
#     )
#     return {
#         "count": len(sizes),
#         "min": min(sizes),
#         "median": median,
#         "mean": mean,
#         "pct_small": pct_small,
#     }


# def uniqueness_risk_on_qids(df_orig, df_anonymized, qids):
#     tup_counts_dp = (
#         df_anonymized[qids]
#         .astype(str)
#         .apply(lambda r: "_".join(r.values), axis=1)
#         .value_counts()
#     )
#     dp_keys = (
#         df_anonymized[qids].astype(str).apply(lambda r: "_".join(r.values), axis=1)
#     )
#     unique_in_dp = (dp_keys.map(tup_counts_dp) == 1).mean()
#     orig_keys = (
#         df_orig[qids]
#         .astype(str)
#         .apply(lambda r: "_".join(r.values), axis=1)
#         .value_counts()
#     )
#     link_counts = dp_keys.map(lambda k: orig_keys.get(k, 0))
#     unique_linkable = (link_counts == 1).mean()
#     return {"unique_in_dp": unique_in_dp, "unique_linkable": unique_linkable}


# def emd_discrete(p_counts, q_counts):
#     keys = sorted(set(list(p_counts.keys()) + list(q_counts.keys())))
#     p, q = [p_counts.get(k, 0) for k in keys], [q_counts.get(k, 0) for k in keys]
#     p, q = np.array(p) / sum(p), np.array(q) / sum(q)
#     emd = np.sum(np.abs(np.cumsum(p) - np.cumsum(q))) / len(keys)
#     return emd


# def compute_t_closeness_stats(df_orig, groups, sensitive):
#     global_counts = df_orig[sensitive].astype(str).value_counts().to_dict()
#     emds, entropies = [], []
#     for g in groups:
#         if len(g) == 0:
#             continue
#         grp_counts = g[sensitive].astype(str).value_counts().to_dict()
#         emds.append(emd_discrete(grp_counts, global_counts))
#         probs = np.array(list(grp_counts.values())) / sum(grp_counts.values())
#         entropies.append(-np.sum([p * math.log2(p) for p in probs if p > 0]))
#     if not emds:
#         return {"avg_emd": None, "max_emd": None, "avg_entropy": None}
#     return {
#         "avg_emd": np.mean(emds),
#         "max_emd": max(emds),
#         "avg_entropy": np.mean(entropies),
#     }


# # ✅ FIXED FUNCTION (typo corrected)
# def sensitive_topk_exposure(groups, sensitive, threshold=0.6):
#     exposures = []
#     for g in groups:
#         if len(g) == 0:
#             continue
#         vc = g[sensitive].astype(str).value_counts(normalize=True)
#         exposures.append(vc.iloc[0] if not vc.empty else 0)
#     exposures = np.array(exposures) if len(exposures) > 0 else np.array([0.0])
#     return {
#         "pct_groups_high_exposure": (exposures > threshold).mean(),
#         "median_top_frac": np.median(exposures),
#     }


# def compute_privacy_metrics_per_eps(df_orig, df_dp, tada_groups, qids, sensitive):
#     gs = group_size_stats(tada_groups)
#     uniq = uniqueness_risk_on_qids(df_orig, df_dp, qids)
#     tclose = compute_t_closeness_stats(df_orig, tada_groups, sensitive)
#     expose = sensitive_topk_exposure(tada_groups, sensitive)
#     return {**gs, **uniq, **tclose, **expose}


# # ------------------------------
# # MAIN DP LOOP
# # ------------------------------
# results, results_privacy = [], []

# for eps in EPS_GRID:
#     print(f"\n--- ε = {eps:.2f} ---")
#     df_dp = df.copy()

#     # make group size k depend on ε (lower ε = larger groups)
#     k_run = max(2, int(round(TA_K * (1.0 - min(eps, 0.9)))))
#     eps_split = max(1e-6, eps / 2.0)
#     tada_groups = build_tada_groups_dp(df, QIDS, LABEL, k=k_run, eps_split=eps_split)
#     print(f"Built {len(tada_groups)} TA-DA groups with k_run={k_run}")

#     # apply ε-dependent perturbation
#     if eps <= 0.1:
#         for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[num] = global_randomize_numeric(df[num].values)
#         for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[cat] = global_randomize_categorical(
#                 df[cat].values, global_domains.get(cat, [])
#             )
#     elif eps <= 1.0:
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 jitter_fraction = 1.0 / max(1e-8, (eps**2))
#                 mids = [
#                     np.mean(arr)
#                     + np.random.uniform(-jitter_fraction, jitter_fraction)
#                     * (arr.max() - arr.min() or 1.0)
#                     for _ in arr
#                 ]
#                 sens = (arr.max() - arr.min()) if (arr.max() - arr.min()) > 0 else 1.0
#                 lap_scale = sens / max(eps, 1e-8)
#                 laps = np.random.laplace(0, lap_scale, size=len(mids))
#                 df_dp.loc[idx, num] = np.array(mids) + laps
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 mode = (
#                     group[cat].mode().iloc[0]
#                     if not group[cat].mode().empty
#                     else global_domains.get(cat, [None])[0]
#                 )
#                 keep_prob = 0.2 + 0.7 * min(eps, 1.0)
#                 reps = [
#                     (
#                         mode
#                         if random.random() < keep_prob
#                         else random.choice(global_domains.get(cat, [mode]))
#                     )
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps
#     else:
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 bins = int(min(30, max(2, round(1 + eps * 2))))
#                 cuts = noisy_quantiles(arr, bins, eps)
#                 mids = []
#                 for v in arr:
#                     pos = np.searchsorted(cuts, v, side="right") - 1
#                     pos = max(0, min(pos, len(cuts) - 2))
#                     l, h = cuts[pos], cuts[pos + 1]
#                     mids.append((l + h) / 2.0)
#                 sens = (arr.max() - arr.min()) if (arr.max() - arr.min()) > 0 else 1.0
#                 lap_scale = sens / max(eps, 1e-8)
#                 df_dp.loc[idx, num] = np.array(mids) + np.random.laplace(
#                     0, lap_scale, size=len(mids)
#                 )
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 freq_idx = group[cat].value_counts().index
#                 topk = categorical_topk_shrink(freq_idx, eps)
#                 reps = [
#                     (
#                         topk[0]
#                         if random.random() < (0.7 + 0.25 * min(eps, 1.0))
#                         else random.choice(topk)
#                     )
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps

#     # Evaluate utility
#     enc = df_dp.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = DecisionTreeClassifier(n_estimators=200, max_depth=10, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
#     results.append((eps, acc, f1))
#     print(f"Accuracy={acc:.4f}, F1={f1:.4f}")

#     # Compute privacy metrics
#     priv = compute_privacy_metrics_per_eps(df, df_dp, tada_groups, QIDS, SENSITIVE[0])
#     priv["epsilon"] = eps
#     priv["k_run"] = k_run
#     results_privacy.append(priv)
#     print(f"Privacy metrics: {priv}")

#     df_dp.to_csv(f"DP_outputs/dp_eps_{eps:.2f}.csv", index=False)

# # ------------------------------
# # SAVE RESULTS
# # ------------------------------
# df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
# df_priv = pd.DataFrame(results_privacy)
# df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
# df_priv.to_csv("DP_outputs/DP_privacy_metrics.csv", index=False)
# print("\n✅ Saved: DP_outputs/DP_summary.csv and DP_outputs/DP_privacy_metrics.csv")

# # ------------------------------
# # PLOTS
# # ------------------------------
# plt.figure(figsize=(9, 5))
# plt.plot(df_res["epsilon"], df_res["accuracy"], "o-", label="Accuracy")
# plt.plot(df_res["epsilon"], df_res["f1_macro"], "x-", label="F1-macro")
# plt.xlabel("ε (Privacy Budget)")
# plt.ylabel("Performance")
# plt.title("Utility vs ε (DP + Target-Aware TA-DA)")
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()

# plt.figure(figsize=(9, 5))
# norm_group_mean = df_priv["mean"] / (
#     df_priv["mean"].max() if df_priv["mean"].max() else 1.0
# )
# plt.plot(
#     df_priv["epsilon"], norm_group_mean, "g-^", label="Normalized Group Size (mean)"
# )
# plt.xlabel("ε (Privacy Budget)")
# plt.ylabel("Privacy Metrics (normalized where appropriate)")
# plt.title("Privacy metrics vs ε (expect privacy ↓ as ε ↑)")
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()

# green plot only
# ==============================================================
# DIFFERENTIAL PRIVACY + TARGET-AWARE TA-DA
# Final version with GREEN Privacy Curve (Effective k vs ε)
# ==============================================================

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

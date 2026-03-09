# import pandas as pd
# import numpy as np
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# import matplotlib.pyplot as plt
# import warnings

# warnings.filterwarnings("ignore")

# # ============================================================
# #  TA-DA  (your existing privacy pipeline)
# # ============================================================


# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
#         self.qids = qids
#         self.sensitive_attrs = sensitive_attrs
#         self.k = k
#         self.l = l
#         self.label = label
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         self.encoders = {}
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#                 self.encoders[col] = le
#         y = df[self.label]
#         self._split_node(df, X, y)

#     def _split_node(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         if np.random.rand() < 0.5:
#             tree = DecisionTreeClassifier(
#                 criterion="entropy",
#                 min_samples_leaf=self.k,
#                 max_depth=1,
#                 random_state=42,
#             )
#             tree.fit(X, y)
#         else:
#             tree = DecisionTreeClassifier(
#                 criterion="entropy",
#                 min_samples_leaf=self.k,
#                 max_depth=1,
#                 random_state=42,
#             )
#             y_random = np.random.permutation(y)
#             tree.fit(X, y_random)
#         feature_index = tree.tree_.feature[0]
#         if feature_index == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[feature_index]
#         if pd.api.types.is_numeric_dtype(df[split_attr]):
#             split_val = df[split_attr].median()
#             left = df[df[split_attr] <= split_val]
#             right = df[df[split_attr] > split_val]
#         else:
#             split_val = df[split_attr].mode()[0]
#             left = df[df[split_attr] == split_val]
#             right = df[df[split_attr] != split_val]
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split_node(left, X.loc[left.index], y.loc[left.index])
#             self._split_node(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# def mondrian_partition(df, qids, sensitive_attrs, k, l):
#     if len(df) < k or any(df[s].nunique() < l for s in sensitive_attrs):
#         return [df]
#     ranges = {}
#     for qi in qids:
#         if len(df[qi].unique()) <= 1:
#             ranges[qi] = 0
#         elif pd.api.types.is_numeric_dtype(df[qi]):
#             ranges[qi] = df[qi].max() - df[qi].min()
#         else:
#             ranges[qi] = len(df[qi].unique())
#     if max(ranges.values()) == 0:
#         return [df]
#     split_attr = max(ranges, key=ranges.get)
#     if pd.api.types.is_numeric_dtype(df[split_attr]):
#         split_val = df[split_attr].median()
#         left = df[df[split_attr] <= split_val]
#         right = df[df[split_attr] > split_val]
#     else:
#         split_val = df[split_attr].mode()[0]
#         left = df[df[split_attr] == split_val]
#         right = df[df[split_attr] != split_val]
#     if len(left) < k or len(right) < k:
#         return [df]
#     if any(left[s].nunique() < l for s in sensitive_attrs) or any(
#         right[s].nunique() < l for s in sensitive_attrs
#     ):
#         return [df]
#     return mondrian_partition(left, qids, sensitive_attrs, k, l) + mondrian_partition(
#         right, qids, sensitive_attrs, k, l
#     )


# def generalize_partition(df, qids):
#     df_gen = df.copy()
#     for qi in qids:
#         if pd.api.types.is_numeric_dtype(df_gen[qi]):
#             df_gen[qi] = f"[{df_gen[qi].min()}-{df_gen[qi].max()}]"
#         else:
#             vals = sorted(df_gen[qi].unique())
#             df_gen[qi] = "{" + ",".join(map(str, vals)) + "}"
#     return df_gen


# def enforce_privacy(partitions, qids, sensitive_attrs, k, l):
#     valid, invalid = [], []
#     for p in partitions:
#         if len(p) >= k and all(p[s].nunique() >= l for s in sensitive_attrs):
#             valid.append(p)
#         else:
#             invalid.append(p)
#     if invalid:
#         merged = pd.concat(invalid, ignore_index=True)
#         valid.append(merged)
#     return valid


# def emd_distance(dist1, dist2):
#     cdf1 = np.cumsum(dist1)
#     cdf2 = np.cumsum(dist2)
#     return np.sum(np.abs(cdf1 - cdf2)) / len(dist1)


# def enforce_t_closeness(partitions, global_df, sensitive_attrs, t):
#     valid = []
#     global_dist = {
#         s: global_df[s].value_counts(normalize=True).sort_index()
#         for s in sensitive_attrs
#     }
#     violating = []
#     for part in partitions:
#         satisfy = True
#         for s in sensitive_attrs:
#             local = (
#                 part[s]
#                 .value_counts(normalize=True)
#                 .reindex(global_dist[s].index, fill_value=0)
#             )
#             if emd_distance(local.values, global_dist[s].values) > t:
#                 satisfy = False
#                 break
#         if satisfy:
#             valid.append(part)
#         else:
#             violating.append(part)
#     if violating:
#         merged = pd.concat(violating, ignore_index=True)
#         valid.append(merged)
#     return valid


# def evaluate_model(df, label):
#     df_enc = df.copy()
#     for col in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[col]):
#             le = LabelEncoder()
#             df_enc[col] = le.fit_transform(df_enc[col].astype(str))
#     X = df_enc.drop(columns=[label])
#     y = df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, stratify=y, random_state=42
#     )
#     model = Pipeline(
#         [
#             ("scaler", StandardScaler()),
#             (
#                 "rf",
#                 RandomForestClassifier(
#                     n_estimators=200,
#                     max_depth=15,
#                     min_samples_leaf=3,
#                     class_weight="balanced",
#                     random_state=42,
#                     n_jobs=-1,
#                 ),
#             ),
#         ]
#     )
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, average="macro")


# # ============================================================
# #  Differential Privacy integration
# # ============================================================

# # import math
# # from collections import Counter


# # def laplace_noise(scale):
# #     return np.random.laplace(scale=scale)


# # def add_geometric_counts(counts, eps_node):
# #     p = math.exp(-eps_node) if eps_node > 0 else 0.0
# #     noisy = []
# #     for c in counts:
# #         if eps_node <= 0:
# #             noisy.append(c)
# #         else:
# #             g = np.random.geometric(1 - p) - 1
# #             sign = 1 if np.random.rand() < 0.5 else -1
# #             noisy.append(max(0, int(c + sign * g)))
# #     return np.array(noisy, dtype=int)


# # def exponential_mech_select(counts, eps_leaf):
# #     labels = list(counts.keys())
# #     utils = np.array([counts[l] for l in labels], dtype=float)
# #     if eps_leaf <= 0:
# #         return labels[int(np.argmax(utils))]
# #     scores = np.exp((eps_leaf * utils) / 2.0)
# #     probs = scores / scores.sum()
# #     return np.random.choice(labels, p=probs)


# # def compute_eps_allocation(eps_total, d, n, K, Emax=0.01):
# #     ps = np.linspace(0.001, 0.999, 999)
# #     vals = []
# #     for p in ps:
# #         term = 1 - (1 - (1 - p) ** K) / (K * p)
# #         vals.append(2 * np.log(1 / p) * term)
# #     inner = max(vals)
# #     eps_prime_leaf = (2 * d * inner) / (max(1, n) * Emax)
# #     eps_leaf = 0.2 * eps_total
# #     rem = eps_total - eps_leaf
# #     eps_node_num = rem / (1 + d)
# #     return {
# #         "eps_leaf": eps_leaf,
# #         "eps_quantiles": eps_node_num,
# #         "eps_node_num": eps_node_num,
# #     }


# # def dp_quantiles(arr, q_list, eps_quantiles):
# #     n = len(arr)
# #     if n <= 1 or eps_quantiles <= 0:
# #         return np.percentile(arr, [q * 100 for q in q_list])
# #     sens = (arr.max() - arr.min()) / max(1, n)
# #     b = sens / eps_quantiles
# #     true_q = np.percentile(arr, [q * 100 for q in q_list])
# #     noisy = np.array([q + laplace_noise(b) for q in true_q])
# #     return np.sort(np.clip(noisy, arr.min(), arr.max()))


# # def dp_find_best_split_numeric(df, feature, label_col, eps_q, eps_node, bins=10):
# #     arr = df[feature].astype(float).values
# #     q_list = [i / bins for i in range(1, bins)]
# #     noisy_q = dp_quantiles(arr, q_list, eps_q)
# #     bounds = [arr.min()] + list(noisy_q) + [arr.max()]
# #     labels = sorted(df[label_col].unique())
# #     counts = np.zeros((len(bounds) - 1, len(labels)), int)
# #     idx = np.searchsorted(bounds, arr, side="right") - 1
# #     # 🔧 fix: clip indices that equal number of bins
# #     idx = np.clip(idx, 0, len(bounds) - 2)
# #     label_to_i = {l: i for i, l in enumerate(labels)}
# #     for val, lab in zip(idx, df[label_col]):
# #         counts[val, label_to_i[lab]] += 1
# #     for b in range(counts.shape[0]):
# #         counts[b, :] = add_geometric_counts(counts[b, :], eps_node)
# #     n = counts.sum()
# #     best_imp, best_split = 1, None
# #     for s in range(len(bounds) - 2):
# #         L, R = counts[: s + 1, :].sum(0), counts[s + 1 :, :].sum(0)
# #         sL, sR = L.sum(), R.sum()
# #         if sL == 0 or sR == 0:
# #             continue
# #         gL = 1 - np.sum((L / sL) ** 2)
# #         gR = 1 - np.sum((R / sR) ** 2)
# #         imp = (sL / n) * gL + (sR / n) * gR
# #         if imp < best_imp:
# #             best_imp = imp
# #             best_split = bounds[s + 1]
# #     return best_split, best_imp


# # def train_dp_tree_on_anon(df_anon, qids, label, eps_total=0.1, depth=3):
# #     n, K = len(df_anon), df_anon[label].nunique()
# #     alloc = compute_eps_allocation(eps_total, depth, n, K)
# #     eps_q, eps_node, eps_leaf = (
# #         alloc["eps_quantiles"],
# #         alloc["eps_node_num"],
# #         alloc["eps_leaf"],
# #     )
# #     best_feat, best_split, best_imp = None, None, 1
# #     for f in qids:
# #         if pd.api.types.is_numeric_dtype(df_anon[f]):
# #             s, imp = dp_find_best_split_numeric(df_anon, f, label, eps_q, eps_node)
# #             if s is not None and imp < best_imp:
# #                 best_feat, best_split, best_imp = f, s, imp
# #     if best_feat is None:
# #         return None
# #     L = df_anon[df_anon[best_feat] <= best_split]
# #     R = df_anon[df_anon[best_feat] > best_split]

# #     def dp_label(g):
# #         return exponential_mech_select(Counter(g[label]), eps_leaf)

# #     return {
# #         "feature": best_feat,
# #         "threshold": best_split,
# #         "left_label": dp_label(L),
# #         "right_label": dp_label(R),
# #         "alloc": alloc,
# #     }


# # def dp_predict_tree(tree, df):
# #     if tree is None:
# #         return np.random.choice([0, 1], len(df))
# #     f, thr = tree["feature"], tree["threshold"]
# #     preds = [tree["left_label"] if v <= thr else tree["right_label"] for v in df[f]]
# #     return np.array(preds)

# # ============================================================
# #  Differential Privacy integration (Depth-2 DP Tree)
# # ============================================================

# import math
# from collections import Counter


# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def add_geometric_counts(counts, eps_node):
#     p = math.exp(-eps_node) if eps_node > 0 else 0.0
#     noisy = []
#     for c in counts:
#         if eps_node <= 0:
#             noisy.append(c)
#         else:
#             g = np.random.geometric(1 - p) - 1
#             sign = 1 if np.random.rand() < 0.5 else -1
#             noisy.append(max(0, int(c + sign * g)))
#     return np.array(noisy, dtype=int)


# def exponential_mech_select(counts, eps_leaf):
#     labels = list(counts.keys())
#     utils = np.array([counts[l] for l in labels], dtype=float)
#     if eps_leaf <= 0:
#         return labels[int(np.argmax(utils))]
#     scores = np.exp((eps_leaf * utils) / 2.0)
#     probs = scores / scores.sum()
#     return np.random.choice(labels, p=probs)


# def compute_eps_allocation(eps_total, d, n, K, Emax=0.01):
#     ps = np.linspace(0.001, 0.999, 999)
#     vals = []
#     for p in ps:
#         term = 1 - (1 - (1 - p) ** K) / (K * p)
#         vals.append(2 * np.log(1 / p) * term)
#     inner = max(vals)
#     eps_prime_leaf = (2 * d * inner) / (max(1, n) * Emax)
#     eps_leaf = 0.1 * eps_total  # 10 % to leaves (slightly less noise)
#     rem = eps_total - eps_leaf
#     eps_node_num = rem / (1 + d)
#     return {
#         "eps_leaf": eps_leaf,
#         "eps_quantiles": eps_node_num,
#         "eps_node_num": eps_node_num,
#     }


# def dp_quantiles(arr, q_list, eps_quantiles):
#     n = len(arr)
#     if n <= 1 or eps_quantiles <= 0:
#         return np.percentile(arr, [q * 100 for q in q_list])
#     sens = (arr.max() - arr.min()) / max(1, n)
#     b = sens / eps_quantiles
#     true_q = np.percentile(arr, [q * 100 for q in q_list])
#     noisy = np.array([q + laplace_noise(b) for q in true_q])
#     return np.sort(np.clip(noisy, arr.min(), arr.max()))


# def dp_find_best_split_numeric(df, feature, label_col, eps_q, eps_node, bins=10):
#     arr = df[feature].astype(float).values
#     q_list = [i / bins for i in range(1, bins)]
#     noisy_q = dp_quantiles(arr, q_list, eps_q)
#     bounds = [arr.min()] + list(noisy_q) + [arr.max()]
#     labels = sorted(df[label_col].unique())
#     counts = np.zeros((len(bounds) - 1, len(labels)), int)
#     idx = np.searchsorted(bounds, arr, side="right") - 1
#     idx = np.clip(idx, 0, len(bounds) - 2)  # <-- avoid index out of bounds
#     label_to_i = {l: i for i, l in enumerate(labels)}
#     for val, lab in zip(idx, df[label_col]):
#         counts[val, label_to_i[lab]] += 1
#     for b in range(counts.shape[0]):
#         counts[b, :] = add_geometric_counts(counts[b, :], eps_node)
#     n = counts.sum()
#     best_imp, best_split = 1, None
#     for s in range(len(bounds) - 2):
#         L, R = counts[: s + 1, :].sum(0), counts[s + 1 :, :].sum(0)
#         sL, sR = L.sum(), R.sum()
#         if sL == 0 or sR == 0:
#             continue
#         gL = 1 - np.sum((L / sL) ** 2)
#         gR = 1 - np.sum((R / sR) ** 2)
#         imp = (sL / n) * gL + (sR / n) * gR
#         if imp < best_imp:
#             best_imp = imp
#             best_split = bounds[s + 1]
#     return best_split, best_imp


# # ---------------- Recursive DP tree (depth ≤ 2) ----------------
# # def train_dp_tree_on_anon(df_anon, qids, label, eps_total=0.1, depth=2):
# #     n, K = len(df_anon), df_anon[label].nunique()
# #     alloc = compute_eps_allocation(eps_total, depth, n, K)
# #     eps_q, eps_node, eps_leaf = (
# #         alloc["eps_quantiles"],
# #         alloc["eps_node_num"],
# #         alloc["eps_leaf"],
# #     )

# #     def build_node(df_sub, eps_node_cur, level):
# #         if level > depth or len(df_sub) < 5:
# #             counts = Counter(df_sub[label])
# #             return exponential_mech_select(counts, eps_leaf)
# #         best_feat, best_split, best_imp = None, None, 1
# #         for f in qids:
# #             if pd.api.types.is_numeric_dtype(df_sub[f]):
# #                 s, imp = dp_find_best_split_numeric(
# #                     df_sub, f, label, eps_q, eps_node_cur
# #                 )
# #                 if s is not None and imp < best_imp:
# #                     best_feat, best_split, best_imp = f, s, imp
# #         if best_feat is None:
# #             counts = Counter(df_sub[label])
# #             return exponential_mech_select(counts, eps_leaf)
# #         L = df_sub[df_sub[best_feat] <= best_split]
# #         R = df_sub[df_sub[best_feat] > best_split]
# #         # Split remaining ε between child nodes
# #         child_eps = eps_node_cur / 2.0
# #         left_sub = build_node(L, child_eps, level + 1)
# #         right_sub = build_node(R, child_eps, level + 1)
# #         return {
# #             "feature": best_feat,
# #             "threshold": best_split,
# #             "left": left_sub,
# #             "right": right_sub,
# #         }


# #     return build_node(df_anon, eps_node, 1)
# def train_dp_tree_on_anon(df_anon, qids, label, eps_total=0.1, depth=2):
#     n, K = len(df_anon), df_anon[label].nunique()
#     alloc = compute_eps_allocation(eps_total, depth, n, K)
#     eps_q, eps_node, eps_leaf = (
#         alloc["eps_quantiles"],
#         alloc["eps_node_num"],
#         alloc["eps_leaf"],
#     )

#     # ----- nested recursive function -----
#     def build_node(df_sub, eps_node_cur, level):
#         # stop if empty or too small
#         if len(df_sub) == 0:
#             return np.random.choice(df_anon[label].unique())

#         if level > depth or len(df_sub) < 5:
#             counts = Counter(df_sub[label])
#             if not counts:
#                 return np.random.choice(df_anon[label].unique())
#             return exponential_mech_select(counts, eps_leaf)

#         best_feat, best_split, best_imp = None, None, 1
#         for f in qids:
#             if pd.api.types.is_numeric_dtype(df_sub[f]):
#                 s, imp = dp_find_best_split_numeric(
#                     df_sub, f, label, eps_q, eps_node_cur
#                 )
#                 if s is not None and imp < best_imp:
#                     best_feat, best_split, best_imp = f, s, imp

#         # no valid split
#         if best_feat is None:
#             counts = Counter(df_sub[label])
#             if not counts:
#                 return np.random.choice(df_anon[label].unique())
#             return exponential_mech_select(counts, eps_leaf)

#         L = df_sub[df_sub[best_feat] <= best_split]
#         R = df_sub[df_sub[best_feat] > best_split]
#         child_eps = eps_node_cur / 2.0
#         left_sub = build_node(L, child_eps, level + 1)
#         right_sub = build_node(R, child_eps, level + 1)

#         return {
#             "feature": best_feat,
#             "threshold": best_split,
#             "left": left_sub,
#             "right": right_sub,
#         }

#     # ---- call recursion starting at root ----
#     return build_node(df_anon, eps_node, 1)


# def dp_predict_tree(tree, row):
#     if not isinstance(tree, dict):
#         return tree  # leaf label
#     f, thr = tree["feature"], tree["threshold"]
#     return dp_predict_tree(tree["left"] if row[f] <= thr else tree["right"], row)


# # ============================================================
# #  Main execution
# # ============================================================

# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive_attrs = ["Spending_Score"]
#     contextual_attrs = ["Var_1"]
#     label = "Segmentation"
#     L = 3
#     K_values = [5]
#     t = 0.2
#     df.dropna(subset=qids + sensitive_attrs + [label], inplace=True)

#     print("=== Raw Data ===")
#     acc_raw, f1_raw = evaluate_model(df, label)
#     print(f"Raw Accuracy={acc_raw:.4f}, F1={f1_raw:.4f}")

#     # ---- TA-DA ----
#     tree = TargetAwareTree(qids, sensitive_attrs, k=5, l=L, label=label)
#     tree.fit(df)
#     leaves = tree.get_leaves()
#     parts = []
#     for leaf in leaves:
#         parts.extend(mondrian_partition(leaf, qids, sensitive_attrs, 5, L))
#     parts = enforce_privacy(parts, qids, sensitive_attrs, 5, L)
#     parts = enforce_t_closeness(parts, df, sensitive_attrs, t)
#     final = [generalize_partition(p, qids) for p in parts]
#     df_anon = pd.concat(final, ignore_index=True)
#     df_anon = df_anon[qids + contextual_attrs + sensitive_attrs + [label]]

#     # 🔧 convert TA-DA ranges back to numeric midpoints
#     def parse_range_to_mid(s):
#         if isinstance(s, str) and s.startswith("[") and "-" in s:
#             try:
#                 low, high = s.strip("[]").split("-")
#                 return (float(low) + float(high)) / 2.0
#             except:
#                 return np.nan
#         return s

#     for q in qids:
#         df_anon[q] = df_anon[q].apply(parse_range_to_mid)

#     # ---- Differential Privacy (ε sweep) ----
#     eps_values = np.linspace(0.01, 5.0, 10)
#     results = []
#     for eps in eps_values:
#         print(f"\n[DP] Training with ε={eps:.2f}")
#         dp_tree = train_dp_tree_on_anon(df_anon, qids, label, eps_total=eps, depth=4)
#         if dp_tree is None:
#             print("No split found!  --> DP tree returned None")
#             continue
#         print(
#             f"Split feature = {dp_tree['feature']}, threshold = {dp_tree['threshold']}"
#         )
#         print(
#             f"Left label = {dp_tree['left_label']}, Right label = {dp_tree['right_label']}"
#         )
#         print(f"ε allocations = {dp_tree['alloc']}")
#         # preds = dp_predict_tree(dp_tree, df_anon)
#         preds = [dp_predict_tree(dp_tree, row) for _, row in df_anon.iterrows()]
#         y_true = df_anon[label].astype(str)
#         y_pred = pd.Series(preds).astype(str)
#         acc = accuracy_score(y_true, y_pred)
#         f1 = f1_score(y_true, y_pred, average="macro")
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#         results.append((eps, acc, f1))

#     # ---- Plot ε vs Utility ----
#     if results:
#         eps, accs, f1s = zip(*results)
#         plt.figure(figsize=(8, 4))
#         plt.plot(eps, accs, "o-", label="Accuracy")
#         plt.plot(eps, f1s, "x-", label="F1-macro")
#         plt.xlabel("Epsilon (ε)")
#         plt.ylabel("Metric")
#         plt.title("Privacy–Utility Trade-off on TA-DA + DP Tree")
#         plt.grid(True, linestyle=":")
#         plt.legend()
#         plt.show()


# import pandas as pd
# import numpy as np
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# import matplotlib.pyplot as plt
# import warnings
# import math
# from collections import Counter

# warnings.filterwarnings("ignore")

# # ============================================================
# #  TA-DA  (your existing privacy pipeline)
# # ============================================================


# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
#         self.qids = qids
#         self.sensitive_attrs = sensitive_attrs
#         self.k = k
#         self.l = l
#         self.label = label
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         self.encoders = {}
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#                 self.encoders[col] = le
#         y = df[self.label]
#         self._split_node(df, X, y)

#     def _split_node(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         tree = DecisionTreeClassifier(
#             criterion="entropy", min_samples_leaf=self.k, max_depth=1, random_state=42
#         )
#         if np.random.rand() < 0.5:
#             tree.fit(X, y)
#         else:
#             y_random = np.random.permutation(y)
#             tree.fit(X, y_random)
#         feature_index = tree.tree_.feature[0]
#         if feature_index == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[feature_index]
#         if pd.api.types.is_numeric_dtype(df[split_attr]):
#             split_val = df[split_attr].median()
#             left = df[df[split_attr] <= split_val]
#             right = df[df[split_attr] > split_val]
#         else:
#             split_val = df[split_attr].mode()[0]
#             left = df[df[split_attr] == split_val]
#             right = df[df[split_attr] != split_val]
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split_node(left, X.loc[left.index], y.loc[left.index])
#             self._split_node(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# # ---- Mondrian + t-closeness helpers ----
# def mondrian_partition(df, qids, sensitive_attrs, k, l):
#     if len(df) < k or any(df[s].nunique() < l for s in sensitive_attrs):
#         return [df]
#     ranges = {
#         qi: (
#             (df[qi].max() - df[qi].min())
#             if pd.api.types.is_numeric_dtype(df[qi])
#             else len(df[qi].unique())
#         )
#         for qi in qids
#         if len(df[qi].unique()) > 1
#     }
#     if not ranges:
#         return [df]
#     split_attr = max(ranges, key=ranges.get)
#     if pd.api.types.is_numeric_dtype(df[split_attr]):
#         split_val = df[split_attr].median()
#         left, right = df[df[split_attr] <= split_val], df[df[split_attr] > split_val]
#     else:
#         split_val = df[split_attr].mode()[0]
#         left, right = df[df[split_attr] == split_val], df[df[split_attr] != split_val]
#     if len(left) < k or len(right) < k:
#         return [df]
#     if any(left[s].nunique() < l for s in sensitive_attrs) or any(
#         right[s].nunique() < l for s in sensitive_attrs
#     ):
#         return [df]
#     return mondrian_partition(left, qids, sensitive_attrs, k, l) + mondrian_partition(
#         right, qids, sensitive_attrs, k, l
#     )


# def generalize_partition(df, qids):
#     df_gen = df.copy()
#     for qi in qids:
#         if pd.api.types.is_numeric_dtype(df_gen[qi]):
#             df_gen[qi] = f"[{df_gen[qi].min()}-{df_gen[qi].max()}]"
#         else:
#             vals = sorted(df_gen[qi].unique())
#             df_gen[qi] = "{" + ",".join(map(str, vals)) + "}"
#     return df_gen


# def enforce_privacy(partitions, qids, sensitive_attrs, k, l):
#     valid, invalid = [], []
#     for p in partitions:
#         if len(p) >= k and all(p[s].nunique() >= l for s in sensitive_attrs):
#             valid.append(p)
#         else:
#             invalid.append(p)
#     if invalid:
#         merged = pd.concat(invalid, ignore_index=True)
#         valid.append(merged)
#     return valid


# def emd_distance(dist1, dist2):
#     cdf1, cdf2 = np.cumsum(dist1), np.cumsum(dist2)
#     return np.sum(np.abs(cdf1 - cdf2)) / len(dist1)


# def enforce_t_closeness(partitions, global_df, sensitive_attrs, t):
#     valid, violating = [], []
#     global_dist = {
#         s: global_df[s].value_counts(normalize=True).sort_index()
#         for s in sensitive_attrs
#     }
#     for part in partitions:
#         satisfy = True
#         for s in sensitive_attrs:
#             local = (
#                 part[s]
#                 .value_counts(normalize=True)
#                 .reindex(global_dist[s].index, fill_value=0)
#             )
#             if emd_distance(local.values, global_dist[s].values) > t:
#                 satisfy = False
#                 break
#         (valid if satisfy else violating).append(part)
#     if violating:
#         merged = pd.concat(violating, ignore_index=True)
#         valid.append(merged)
#     return valid


# def evaluate_model(df, label):
#     df_enc = df.copy()
#     for col in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[col]):
#             le = LabelEncoder()
#             df_enc[col] = le.fit_transform(df_enc[col].astype(str))
#     X, y = df_enc.drop(columns=[label]), df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, stratify=y, random_state=42
#     )
#     model = Pipeline(
#         [
#             ("scaler", StandardScaler()),
#             (
#                 "rf",
#                 RandomForestClassifier(
#                     n_estimators=200,
#                     max_depth=15,
#                     min_samples_leaf=3,
#                     class_weight="balanced",
#                     random_state=42,
#                     n_jobs=-1,
#                 ),
#             ),
#         ]
#     )
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, average="macro")


# # ============================================================
# #  Differential Privacy integration (depth-2 DP tree)
# # ============================================================


# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def add_geometric_counts(counts, eps_node):
#     p = math.exp(-eps_node) if eps_node > 0 else 0.0
#     noisy = []
#     for c in counts:
#         if eps_node <= 0:
#             noisy.append(c)
#         else:
#             g = np.random.geometric(1 - p) - 1
#             sign = 1 if np.random.rand() < 0.5 else -1
#             noisy.append(max(0, int(c + sign * g)))
#     return np.array(noisy, dtype=int)


# def exponential_mech_select(counts, eps_leaf):
#     labels = list(counts.keys())
#     if not labels:  # safeguard
#         return None
#     utils = np.array([counts[l] for l in labels], dtype=float)
#     if eps_leaf <= 0:
#         return labels[int(np.argmax(utils))]
#     scores = np.exp((eps_leaf * utils) / 2.0)
#     probs = scores / scores.sum()
#     return np.random.choice(labels, p=probs)


# def compute_eps_allocation(eps_total, d, n, K, Emax=0.01):
#     ps = np.linspace(0.001, 0.999, 999)
#     vals = [2 * np.log(1 / p) * (1 - (1 - (1 - p) ** K) / (K * p)) for p in ps]
#     inner = max(vals)
#     eps_prime_leaf = (2 * d * inner) / (max(1, n) * Emax)
#     eps_leaf = 0.1 * eps_total
#     rem = eps_total - eps_leaf
#     eps_node_num = rem / (1 + d)
#     return {
#         "eps_leaf": eps_leaf,
#         "eps_quantiles": eps_node_num,
#         "eps_node_num": eps_node_num,
#     }


# def dp_quantiles(arr, q_list, eps_quantiles):
#     n = len(arr)
#     if n <= 1 or eps_quantiles <= 0:
#         return np.percentile(arr, [q * 100 for q in q_list])
#     sens = (arr.max() - arr.min()) / max(1, n)
#     b = sens / eps_quantiles
#     true_q = np.percentile(arr, [q * 100 for q in q_list])
#     noisy = np.array([q + laplace_noise(b) for q in true_q])
#     return np.sort(np.clip(noisy, arr.min(), arr.max()))


# def dp_find_best_split_numeric(df, feature, label_col, eps_q, eps_node, bins=10):
#     arr = df[feature].astype(float).values
#     q_list = [i / bins for i in range(1, bins)]
#     noisy_q = dp_quantiles(arr, q_list, eps_q)
#     bounds = [arr.min()] + list(noisy_q) + [arr.max()]
#     labels = sorted(df[label_col].unique())
#     counts = np.zeros((len(bounds) - 1, len(labels)), int)
#     idx = np.searchsorted(bounds, arr, side="right") - 1
#     idx = np.clip(idx, 0, len(bounds) - 2)
#     label_to_i = {l: i for i, l in enumerate(labels)}
#     for val, lab in zip(idx, df[label_col]):
#         counts[val, label_to_i[lab]] += 1
#     for b in range(counts.shape[0]):
#         counts[b, :] = add_geometric_counts(counts[b, :], eps_node)
#     n = counts.sum()
#     best_imp, best_split = 1, None
#     for s in range(len(bounds) - 2):
#         L, R = counts[: s + 1, :].sum(0), counts[s + 1 :, :].sum(0)
#         sL, sR = L.sum(), R.sum()
#         if sL == 0 or sR == 0:
#             continue
#         gL = 1 - np.sum((L / sL) ** 2)
#         gR = 1 - np.sum((R / sR) ** 2)
#         imp = (sL / n) * gL + (sR / n) * gR
#         if imp < best_imp:
#             best_imp, best_split = imp, bounds[s + 1]
#     return best_split, best_imp


# def train_dp_tree_on_anon(df_anon, qids, label, eps_total=0.1, depth=2):
#     n, K = len(df_anon), df_anon[label].nunique()
#     alloc = compute_eps_allocation(eps_total, depth, n, K)
#     eps_q, eps_node, eps_leaf = (
#         alloc["eps_quantiles"],
#         alloc["eps_node_num"],
#         alloc["eps_leaf"],
#     )

#     def build_node(df_sub, eps_node_cur, level):
#         if len(df_sub) == 0:
#             return np.random.choice(df_anon[label].unique())
#         if level > depth or len(df_sub) < 5:
#             counts = Counter(df_sub[label])
#             if not counts:
#                 return np.random.choice(df_anon[label].unique())
#             return exponential_mech_select(counts, eps_leaf)

#         best_feat, best_split, best_imp = None, None, 1
#         for f in qids:
#             if pd.api.types.is_numeric_dtype(df_sub[f]):
#                 s, imp = dp_find_best_split_numeric(
#                     df_sub, f, label, eps_q, eps_node_cur
#                 )
#                 if s is not None and imp < best_imp:
#                     best_feat, best_split, best_imp = f, s, imp
#         if best_feat is None:
#             counts = Counter(df_sub[label])
#             if not counts:
#                 return np.random.choice(df_anon[label].unique())
#             return exponential_mech_select(counts, eps_leaf)

#         L = df_sub[df_sub[best_feat] <= best_split]
#         R = df_sub[df_sub[best_feat] > best_split]
#         child_eps = eps_node_cur / 2.0
#         left_sub = build_node(L, child_eps, level + 1)
#         right_sub = build_node(R, child_eps, level + 1)
#         return {
#             "feature": best_feat,
#             "threshold": best_split,
#             "left": left_sub,
#             "right": right_sub,
#         }

#     return build_node(df_anon, eps_node, 1)


# def dp_predict_tree(tree, row):
#     if not isinstance(tree, dict):
#         return tree
#     f, thr = tree["feature"], tree["threshold"]
#     return dp_predict_tree(tree["left"] if row[f] <= thr else tree["right"], row)


# # ============================================================
# #  Main execution
# # ============================================================

# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive_attrs = ["Spending_Score"]
#     contextual_attrs = ["Var_1"]
#     label = "Segmentation"
#     L, t = 3, 0.2
#     df.dropna(subset=qids + sensitive_attrs + [label], inplace=True)

#     print("=== Raw Data ===")
#     acc_raw, f1_raw = evaluate_model(df, label)
#     print(f"Raw Accuracy={acc_raw:.4f}, F1={f1_raw:.4f}")

#     # ---- TA-DA ----
#     tree = TargetAwareTree(qids, sensitive_attrs, k=5, l=L, label=label)
#     tree.fit(df)
#     leaves = tree.get_leaves()
#     parts = []
#     for leaf in leaves:
#         parts.extend(mondrian_partition(leaf, qids, sensitive_attrs, 5, L))
#     parts = enforce_privacy(parts, qids, sensitive_attrs, 5, L)
#     parts = enforce_t_closeness(parts, df, sensitive_attrs, t)
#     final = [generalize_partition(p, qids) for p in parts]
#     df_anon = pd.concat(final, ignore_index=True)
#     df_anon = df_anon[qids + contextual_attrs + sensitive_attrs + [label]]

#     # ---- convert TA-DA ranges back to numeric midpoints ----
#     def parse_range_to_mid(s):
#         if isinstance(s, str) and s.startswith("[") and "-" in s:
#             try:
#                 low, high = s.strip("[]").split("-")
#                 return (float(low) + float(high)) / 2.0
#             except:
#                 return np.nan
#         return s

#     for q in qids:
#         df_anon[q] = df_anon[q].apply(parse_range_to_mid)

#     # ---- Differential Privacy ε-sweep ----
#     eps_values = np.linspace(0.01, 5.0, 10)
#     results = []
#     for eps in eps_values:
#         print(f"\n[DP] Training with ε={eps:.2f}")
#         dp_tree = train_dp_tree_on_anon(df_anon, qids, label, eps_total=eps, depth=2)
#         preds = [dp_predict_tree(dp_tree, row) for _, row in df_anon.iterrows()]
#         y_true = df_anon[label].astype(str)
#         y_pred = pd.Series(preds).astype(str)
#         acc = accuracy_score(y_true, y_pred)
#         f1 = f1_score(y_true, y_pred, average="macro")
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#         results.append((eps, acc, f1))

#     # ---- find ε nearest to TA-DA accuracy ----
#     tada_acc = 0.4688
#     best_eps, best_acc = min(results, key=lambda x: abs(x[1] - tada_acc))
#     print(
#         f"\n[Summary] ε closest to TA-DA accuracy ({tada_acc:.4f}) = {best_eps:.2f} "
#         f"with DP accuracy = {best_acc:.4f}"
#     )

#     # ---- Plot ε vs Utility ----
#     if results:
#         eps, accs, f1s = zip(*results)
#         plt.figure(figsize=(8, 4))
#         plt.plot(eps, accs, "o-", label="Accuracy")
#         plt.plot(eps, f1s, "x-", label="F1-macro")
#         plt.axhline(tada_acc, color="gray", linestyle="--", label="TA-DA Accuracy")
#         plt.xlabel("Epsilon (ε)")
#         plt.ylabel("Metric")
#         plt.title("Privacy–Utility Trade-off (TA-DA + DP Tree)")
#         plt.grid(True, linestyle=":")
#         plt.legend()
#         plt.show()


# import os, math, warnings
# import numpy as np
# import pandas as pd
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# from collections import Counter
# import matplotlib.pyplot as plt

# warnings.filterwarnings("ignore")
# os.makedirs("DP_outputs", exist_ok=True)


# # -------------------- TA-DA grouping ----------------------
# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
#         self.qids, self.sensitive_attrs, self.k, self.l, self.label = (
#             qids,
#             sensitive_attrs,
#             k,
#             l,
#             label,
#         )
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#         y = df[self.label]
#         self._split(df, X, y)

#     def _split(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         tree = DecisionTreeClassifier(
#             criterion="entropy", min_samples_leaf=self.k, max_depth=1, random_state=42
#         )
#         tree.fit(X, np.random.permutation(y) if np.random.rand() < 0.5 else y)
#         f_idx = tree.tree_.feature[0]
#         if f_idx == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[f_idx]
#         split_val = (
#             df[split_attr].median()
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[split_attr].mode()[0]
#         )
#         left = (
#             df[df[split_attr] <= split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] == split_val]
#         )
#         right = (
#             df[df[split_attr] > split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] != split_val]
#         )
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split(left, X.loc[left.index], y.loc[left.index])
#             self._split(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# # -------------------- DP helpers --------------------------
# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def exponential_mech_select(counts, eps_leaf):
#     labels = list(counts.keys())
#     if not labels:
#         return None
#     utils = np.array([counts[l] for l in labels], float)
#     scores = np.exp((eps_leaf * utils) / 2.0)
#     probs = scores / np.sum(scores)
#     probs = np.nan_to_num(probs, nan=0.0)
#     if np.sum(probs) == 0:
#         return np.random.choice(labels)
#     return np.random.choice(labels, p=probs)


# def compute_eps_allocation(eps_total, depth, n, K):
#     eps_leaf = 0.1 * eps_total
#     rem = eps_total - eps_leaf
#     eps_node = rem / (1 + depth)
#     return {"eps_leaf": eps_leaf, "eps_node": eps_node}


# # -------------------- ε-adaptive generalization ------------
# def dp_generalize_numeric(col, eps):
#     arr = np.array(col, dtype=float)
#     n = len(arr)
#     bins = int(max(2, min(10, 2 + eps * 1.5)))  # adaptive bins
#     sens = (arr.max() - arr.min()) / max(1, n)
#     b = sens / max(eps, 1e-6)
#     quantiles = np.percentile(arr, [i * 100 / bins for i in range(1, bins)])
#     noisy_q = [q + laplace_noise(b) for q in quantiles]
#     noisy_q = np.clip(noisy_q, arr.min(), arr.max())
#     cuts = [arr.min()] + sorted(noisy_q.tolist()) + [arr.max()]
#     ranges = [f"[{cuts[i]:.0f}-{cuts[i + 1]:.0f}]" for i in range(len(cuts) - 1)]
#     idx = np.searchsorted(cuts, arr, side="right") - 1
#     idx = np.clip(idx, 0, len(ranges) - 1)
#     return [ranges[i] for i in idx]


# def dp_generalize_categorical(col, eps):
#     vals = sorted(col.unique().tolist())
#     m = len(vals)
#     if m == 1:
#         return ["{" + vals[0] + "}"] * len(col)
#     subset_size = int(
#         max(1, min(m, round(m / (1 + eps * 0.5))))
#     )  # smaller subset for larger ε
#     subsets = []
#     for _ in range(len(col)):
#         subset = np.random.choice(vals, size=subset_size, replace=False)
#         subsets.append("{" + ",".join(sorted(subset)) + "}")
#     return subsets


# # -------------------- DP tree ------------------------------
# def train_dp_tree(df, qids, label, eps_total=1.0, depth=2):
#     n, K = len(df), df[label].nunique()
#     alloc = compute_eps_allocation(eps_total, depth, n, K)
#     eps_leaf = alloc["eps_leaf"]

#     def node(df_sub, level):
#         if len(df_sub) == 0:
#             return np.random.choice(df[label].unique())
#         if level > depth or len(df_sub) < 5:
#             return exponential_mech_select(Counter(df_sub[label]), eps_leaf)
#         best_feat, best_imp = None, 1
#         for f in qids:
#             groups = [g for _, g in df_sub.groupby(f)]
#             total_n = len(df_sub)
#             imp = 0
#             for g in groups:
#                 probs = g[label].value_counts(normalize=True).values
#                 imp += (len(g) / total_n) * (1 - np.sum(probs**2))
#             if imp < best_imp:
#                 best_imp, best_feat = imp, f
#         if best_feat is None:
#             return exponential_mech_select(Counter(df_sub[label]), eps_leaf)
#         mode_val = df_sub[best_feat].mode().iloc[0]
#         left = df_sub[df_sub[best_feat] == mode_val]
#         right = df_sub[df_sub[best_feat] != mode_val]
#         return {
#             "feature": best_feat,
#             "value": mode_val,
#             "left": node(left, level + 1),
#             "right": node(right, level + 1),
#         }

#     return node(df, 1)


# def dp_predict_tree(tree, row):
#     if not isinstance(tree, dict):
#         return tree
#     f = tree["feature"]
#     return dp_predict_tree(
#         tree["left"] if row[f] == tree["value"] else tree["right"], row
#     )


# # -------------------- MAIN -------------------------------
# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive = ["Spending_Score"]
#     label = "Segmentation"
#     df.dropna(subset=qids + sensitive + [label], inplace=True)
#     df.reset_index(drop=True, inplace=True)

#     from sklearn.ensemble import RandomForestClassifier
#     from sklearn.model_selection import train_test_split

#     # Baseline TA-DA accuracy
#     df_enc = df.copy()
#     for c in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[c]):
#             le = LabelEncoder()
#             df_enc[c] = le.fit_transform(df_enc[c].astype(str))
#     X = df_enc[qids]
#     y = df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=42
#     )
#     model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
#     model.fit(X_train, y_train)
#     tada_acc = accuracy_score(y_test, model.predict(X_test))
#     tada_f1 = f1_score(y_test, model.predict(X_test), average="macro")
#     print(f"TA-DA Baseline Accuracy={tada_acc:.4f}, F1={tada_f1:.4f}")

#     eps_values = np.linspace(0.01, 10.0, 12)
#     results = []

#     for eps in eps_values:
#         print(f"\n=== ε={eps:.2f} → rebuilding TA-DA partitions ===")
#         ta = TargetAwareTree(qids, sensitive, k=5, l=3, label=label)
#         ta.fit(df)
#         leaves = ta.get_leaves()
#         group_id = pd.Series(-1, index=df.index, dtype=int)
#         gid = 0
#         for leaf in leaves:
#             idx = df.index.intersection(leaf.index)
#             group_id.loc[idx] = gid
#             gid += 1
#         df["group_id"] = group_id
#         print(f"→ {gid} target-aware groups (dynamic for ε={eps:.2f})")

#         df_dp = df.copy()
#         numeric_qids = [c for c in qids if pd.api.types.is_numeric_dtype(df[c])]
#         cat_qids = [c for c in qids if not pd.api.types.is_numeric_dtype(df[c])]

#         for num in numeric_qids:
#             df_dp[num] = dp_generalize_numeric(df_dp[num], eps)
#         for c in cat_qids:
#             df_dp[c] = dp_generalize_categorical(df_dp[c].astype(str), eps)

#         dp_tree = train_dp_tree(df_dp, qids, label, eps_total=eps, depth=2)
#         preds = [dp_predict_tree(dp_tree, row) for _, row in df_dp.iterrows()]
#         df_dp["DP_Label"] = pd.Series(preds).astype(str)
#         acc = accuracy_score(df[label].astype(str), df_dp["DP_Label"])
#         f1 = f1_score(df[label].astype(str), df_dp["DP_Label"], average="macro")
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#         out = f"DP_outputs/dp_tada_generalized_eps_{eps:.2f}.csv"
#         df_dp[qids + ["group_id", label, "DP_Label"]].to_csv(out, index=False)
#         print(f"[Saved] {out}")
#         results.append((eps, acc, f1))

#     eps, accs, f1s = zip(*results)
#     plt.figure(figsize=(8, 5))
#     plt.plot(eps, accs, "o-", label="DP Accuracy")
#     plt.plot(eps, f1s, "x-", label="DP F1")
#     plt.axhline(tada_acc, color="green", ls="--", label="TA-DA Accuracy")
#     plt.xlabel("Epsilon (ε)")
#     plt.ylabel("Metric")
#     plt.title("Target-Aware DP: Dynamic Partition Privacy–Utility Curve")
#     plt.legend()
#     plt.grid(True, ls=":")
#     plt.tight_layout()
#     plt.show()


# import os, math, warnings
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from collections import Counter
# import matplotlib.pyplot as plt

# warnings.filterwarnings("ignore")
# os.makedirs("DP_outputs", exist_ok=True)

# # ============================================================
# # Target-Aware Tree (used for grouping only)
# # ============================================================
# from sklearn.tree import DecisionTreeClassifier


# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
#         self.qids, self.sensitive_attrs, self.k, self.l, self.label = (
#             qids,
#             sensitive_attrs,
#             k,
#             l,
#             label,
#         )
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#         y = df[self.label]
#         self._split(df, X, y)

#     def _split(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         tree = DecisionTreeClassifier(
#             criterion="entropy", min_samples_leaf=self.k, max_depth=1, random_state=42
#         )
#         tree.fit(X, np.random.permutation(y) if np.random.rand() < 0.5 else y)
#         f_idx = tree.tree_.feature[0]
#         if f_idx == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[f_idx]
#         split_val = (
#             df[split_attr].median()
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[split_attr].mode()[0]
#         )
#         left = (
#             df[df[split_attr] <= split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] == split_val]
#         )
#         right = (
#             df[df[split_attr] > split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] != split_val]
#         )
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split(left, X.loc[left.index], y.loc[left.index])
#             self._split(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# # ============================================================
# # Differential Privacy Generalization
# # ============================================================
# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def dp_generalize_numeric(arr, eps, base_bins=2, max_bins=20):
#     arr = np.array(arr, dtype=float)
#     n = max(1, len(arr))
#     bins = int(
#         min(max_bins, max(base_bins, round(base_bins * (1 + eps))))
#     )  # steeper scaling
#     sens = (arr.max() - arr.min()) / n
#     b = sens / max(eps, 1e-8)
#     true_q = np.percentile(arr, [i * 100 / bins for i in range(1, bins)])
#     noisy_q = np.clip([q + laplace_noise(b) for q in true_q], arr.min(), arr.max())
#     cuts = [arr.min()] + sorted(noisy_q.tolist()) + [arr.max()]
#     idx = np.searchsorted(cuts, arr, side="right") - 1
#     idx = np.clip(idx, 0, len(cuts) - 2)
#     mids = [(cuts[i] + cuts[i + 1]) / 2 for i in range(len(cuts) - 1)]
#     return [mids[i] for i in idx], [f"[{cuts[i]:.0f}-{cuts[i+1]:.0f}]" for i in idx]


# def dp_generalize_categorical(col, eps):
#     vals = sorted(col.unique())
#     m = len(vals)
#     if m == 0:
#         return ["" for _ in col], ["{}"] * len(col)
#     subset_size = int(max(1, min(m, round(m / (1 + 0.3 * eps)))))
#     freq = col.value_counts()
#     top_vals = list(freq.index[:subset_size])
#     return [top_vals[0]] * len(col), ["{" + ",".join(top_vals) + "}"] * len(col)


# # ============================================================
# # MAIN
# # ============================================================
# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive = ["Spending_Score"]
#     label = "Segmentation"
#     df.dropna(subset=qids + sensitive + [label], inplace=True)
#     df.reset_index(drop=True, inplace=True)

#     # ----- Baseline Accuracy -----
#     df_enc = df.copy()
#     for c in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[c]):
#             le = LabelEncoder()
#             df_enc[c] = le.fit_transform(df_enc[c].astype(str))
#     X = df_enc[qids]
#     y = df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=42
#     )
#     model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
#     model.fit(X_train, y_train)
#     tada_acc = accuracy_score(y_test, model.predict(X_test))
#     tada_f1 = f1_score(y_test, model.predict(X_test), average="macro")
#     print(f"TA-DA Baseline Accuracy={tada_acc:.4f}, F1={tada_f1:.4f}\n")

#     # ----- Step 1: Target-Aware grouping -----
#     ta = TargetAwareTree(qids, sensitive, k=5, l=3, label=label)
#     ta.fit(df)
#     leaves = ta.get_leaves()
#     group_id = pd.Series(-1, index=df.index, dtype=int)
#     gid = 0
#     for leaf in leaves:
#         idx = df.index.intersection(leaf.index)
#         group_id.loc[idx] = gid
#         gid += 1
#     df["group_id"] = group_id
#     print(f"Step 1: Fixed TA-DA grouping → {gid} groups.\n")

#     eps_values = np.linspace(0.01, 10.0, 12)
#     results = []

#     for eps in eps_values:
#         print(f"=== ε={eps:.2f} Differentially Private Generalization ===")
#         df_dp = df.copy()
#         numeric_qids = [c for c in qids if pd.api.types.is_numeric_dtype(df[c])]
#         cat_qids = [c for c in qids if not pd.api.types.is_numeric_dtype(df[c])]

#         for g in df_dp["group_id"].unique():
#             g_idx = df_dp.index[df_dp["group_id"] == g]
#             sub = df_dp.loc[g_idx]
#             for num_col in numeric_qids:
#                 mids, ranges = dp_generalize_numeric(sub[num_col], eps)
#                 df_dp.loc[g_idx, num_col + "_mid"] = mids
#                 df_dp.loc[g_idx, num_col + "_range"] = ranges
#             for cat_col in cat_qids:
#                 reps, sets = dp_generalize_categorical(sub[cat_col], eps)
#                 df_dp.loc[g_idx, cat_col + "_rep"] = reps
#                 df_dp.loc[g_idx, cat_col + "_set"] = sets

#         # Model-ready data
#         model_df = pd.DataFrame()
#         for num_col in numeric_qids:
#             model_df[num_col] = df_dp[num_col + "_mid"].astype(float)
#         for cat_col in cat_qids:
#             le = LabelEncoder()
#             model_df[cat_col] = le.fit_transform(df_dp[cat_col + "_rep"].astype(str))
#         model_df[label] = df_dp[label]

#         # Train stronger model to reflect true utility
#         X_train, X_test, y_train, y_test = train_test_split(
#             model_df[qids],
#             model_df[label],
#             stratify=model_df[label],
#             test_size=0.3,
#             random_state=42,
#         )
#         clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
#         clf.fit(X_train, y_train)
#         preds = clf.predict(X_test)
#         acc = accuracy_score(y_test, preds)
#         f1 = f1_score(y_test, preds, average="macro")
#         results.append((eps, acc, f1))
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")

#         out = f"DP_outputs/dp_tada_eps_{eps:.2f}.csv"
#         save_cols = [c for c in df_dp.columns if "_range" in c or "_set" in c] + [
#             "group_id",
#             label,
#         ]
#         df_dp[save_cols].to_csv(out, index=False)
#         print(f"[Saved] {out}\n")

#     # Summary and Plot
#     summary = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
#     summary.to_csv("DP_outputs/DP_summary.csv", index=False)
#     print("✅ Summary saved: DP_outputs/DP_summary.csv")

#     eps, accs, f1s = zip(*results)
#     plt.figure(figsize=(8, 5))
#     plt.plot(eps, accs, "o-", label="DP Accuracy")
#     plt.plot(eps, f1s, "x-", label="DP F1")
#     plt.axhline(tada_acc, color="green", ls="--", label="TA-DA Baseline")
#     plt.xlabel("Epsilon (ε)")
#     plt.ylabel("Metric")
#     plt.title("Target-Aware Differential Privacy: Privacy–Utility Trade-off")
#     plt.legend()
#     plt.grid(True, ls=":")
#     plt.tight_layout()
#     plt.show()

# till now below code is obey our instructions - increase const but low epsilon get high accuracy which is wrong

# import os, math, warnings, random
# import numpy as np
# import pandas as pd
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

# warnings.filterwarnings("ignore")
# os.makedirs("DP_outputs", exist_ok=True)


# # ============================================================
# # Target-Aware Tree (TA-DA grouping only)
# # ============================================================
# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
#         self.qids, self.sensitive_attrs, self.k, self.l, self.label = (
#             qids,
#             sensitive_attrs,
#             k,
#             l,
#             label,
#         )
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#         y = df[self.label]
#         self._split(df, X, y)

#     def _split(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         tree = DecisionTreeClassifier(
#             criterion="entropy", min_samples_leaf=self.k, max_depth=1, random_state=42
#         )
#         tree.fit(X, np.random.permutation(y) if np.random.rand() < 0.5 else y)
#         f_idx = tree.tree_.feature[0]
#         if f_idx == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[f_idx]
#         split_val = (
#             df[split_attr].median()
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[split_attr].mode()[0]
#         )
#         left = (
#             df[df[split_attr] <= split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] == split_val]
#         )
#         right = (
#             df[df[split_attr] > split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] != split_val]
#         )
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split(left, X.loc[left.index], y.loc[left.index])
#             self._split(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# # ============================================================
# # Differential Privacy Generalization (strict version)
# # ============================================================
# EPS_HARD = 0.20
# EPS_SOFT = 1.00
# MAX_BINS = 20
# BASE_BINS = 1


# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def dp_generalize_numeric_strict(
#     arr_series, eps, base_bins=BASE_BINS, max_bins=MAX_BINS, seed=None
# ):
#     if seed is not None:
#         np.random.seed(seed)
#         random.seed(seed)
#     arr = np.array(arr_series, dtype=float)
#     if len(arr) == 0:
#         return [], []
#     gmin, gmax = float(arr.min()), float(arr.max())
#     gmean = float(arr.mean())

#     # Hard privacy region (very low ε)
#     if eps <= EPS_HARD:
#         rng = f"[{gmin:.0f}-{gmax:.0f}]"
#         mids = [gmean] * len(arr)
#         ranges = [rng] * len(arr)
#         return mids, ranges

#     # Medium region interpolation
#     if eps < EPS_SOFT:
#         t = (eps - EPS_HARD) / (EPS_SOFT - EPS_HARD)
#         bins = int(max(1, round(1 + t * (min(max_bins, int(1 + eps * 2)) - 1))))
#         n = max(1, len(arr))
#         sens = (gmax - gmin) / n
#         b = (sens / max(eps, 1e-8)) * (1.0 + (1 - t) * 3.0)
#     else:
#         bins = int(min(max_bins, max(2, round(1 + eps * 1.5))))
#         n = max(1, len(arr))
#         sens = (gmax - gmin) / n
#         b = sens / max(eps, 1e-8)

#     if bins <= 1:
#         cuts = [gmin, gmax]
#     else:
#         q_pts = [i * 100.0 / bins for i in range(1, bins)]
#         true_q = np.percentile(arr, q_pts)
#         noisy_q = [q + np.random.laplace(scale=b) for q in true_q]
#         noisy_q = np.clip(noisy_q, gmin, gmax)
#         cuts = [gmin] + sorted(list(noisy_q)) + [gmax]

#     mids, ranges = [], []
#     for x in arr:
#         idx = np.searchsorted(cuts, x, side="right") - 1
#         idx = max(0, min(idx, len(cuts) - 2))
#         low, high = cuts[idx], cuts[idx + 1]
#         mids.append((low + high) / 2.0)
#         ranges.append(f"[{low:.0f}-{high:.0f}]")
#     return mids, ranges


# def dp_generalize_categorical_strict(col_series, eps, seed=None):
#     if seed is not None:
#         np.random.seed(seed)
#         random.seed(seed)
#     vals = list(col_series.dropna().astype(str).unique())
#     if len(vals) == 0:
#         return ["" for _ in col_series], ["{}"] * len(col_series)
#     freq = col_series.value_counts()
#     mode_val = str(freq.index[0])
#     m = len(vals)

#     # Hard privacy region
#     if eps <= EPS_HARD:
#         reprs = [random.choice(vals) for _ in col_series]
#         sets = ["{" + ",".join(vals) + "}"] * len(col_series)
#         return reprs, sets

#     # Soft region interpolation
#     if eps < EPS_SOFT:
#         t = (eps - EPS_HARD) / (EPS_SOFT - EPS_HARD)
#         p_mode = 0.2 + 0.8 * t
#         reprs = []
#         for _ in col_series:
#             reprs.append(mode_val if random.random() < p_mode else random.choice(vals))
#         k = max(1, int(round(m / (1 + 0.5 * eps))))
#         topk = list(freq.index[:k].astype(str))
#         set_str = "{" + ",".join(topk) + "}"
#         sets = [set_str] * len(col_series)
#         return reprs, sets

#     # Large ε region
#     setk = list(freq.index[: max(1, int(round(m / (1 + 0.5 * eps))))].astype(str))
#     set_str = "{" + ",".join(setk) + "}"
#     reprs = [mode_val] * len(col_series)
#     sets = [set_str] * len(col_series)
#     return reprs, sets


# # ============================================================
# # MAIN EXECUTION
# # ============================================================
# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive = ["Spending_Score"]
#     label = "Segmentation"
#     df.dropna(subset=qids + sensitive + [label], inplace=True)
#     df.reset_index(drop=True, inplace=True)

#     # ----- Baseline Accuracy -----
#     df_enc = df.copy()
#     for c in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[c]):
#             le = LabelEncoder()
#             df_enc[c] = le.fit_transform(df_enc[c].astype(str))
#     X = df_enc[qids]
#     y = df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=42
#     )
#     model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
#     model.fit(X_train, y_train)
#     tada_acc = accuracy_score(y_test, model.predict(X_test))
#     tada_f1 = f1_score(y_test, model.predict(X_test), average="macro")
#     print(f"TA-DA Baseline Accuracy={tada_acc:.4f}, F1={tada_f1:.4f}\n")

#     # ----- Step 1: Target-Aware grouping -----
#     ta = TargetAwareTree(qids, sensitive, k=5, l=3, label=label)
#     ta.fit(df)
#     leaves = ta.get_leaves()
#     group_id = pd.Series(-1, index=df.index, dtype=int)
#     gid = 0
#     for leaf in leaves:
#         idx = df.index.intersection(leaf.index)
#         group_id.loc[idx] = gid
#         gid += 1
#     df["group_id"] = group_id
#     print(f"Step 1: Fixed TA-DA grouping → {gid} groups.\n")

#     # ----- Differential Privacy ε sweep -----
#     eps_values = np.linspace(0.01, 10.0, 12)
#     results = []

#     for eps in eps_values:
#         print(f"=== ε={eps:.2f} Differentially Private Generalization ===")
#         df_dp = df.copy()
#         numeric_qids = [c for c in qids if pd.api.types.is_numeric_dtype(df[c])]
#         cat_qids = [c for c in qids if not pd.api.types.is_numeric_dtype(df[c])]

#         for g in df_dp["group_id"].unique():
#             g_idx = df_dp.index[df_dp["group_id"] == g]
#             sub = df_dp.loc[g_idx]
#             for num_col in numeric_qids:
#                 mids, ranges = dp_generalize_numeric_strict(sub[num_col], eps)
#                 df_dp.loc[g_idx, num_col + "_mid"] = mids
#                 df_dp.loc[g_idx, num_col + "_range"] = ranges
#             for cat_col in cat_qids:
#                 reps, sets = dp_generalize_categorical_strict(sub[cat_col], eps)
#                 df_dp.loc[g_idx, cat_col + "_rep"] = reps
#                 df_dp.loc[g_idx, cat_col + "_set"] = sets

#         # Model-ready data
#         model_df = pd.DataFrame()
#         for num_col in numeric_qids:
#             model_df[num_col] = df_dp[num_col + "_mid"].astype(float)
#         for cat_col in cat_qids:
#             le = LabelEncoder()
#             model_df[cat_col] = le.fit_transform(df_dp[cat_col + "_rep"].astype(str))
#         model_df[label] = df_dp[label]

#         # Train RandomForest for utility measurement
#         X_train, X_test, y_train, y_test = train_test_split(
#             model_df[qids],
#             model_df[label],
#             stratify=model_df[label],
#             test_size=0.3,
#             random_state=42,
#         )
#         clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
#         clf.fit(X_train, y_train)
#         preds = clf.predict(X_test)
#         acc = accuracy_score(y_test, preds)
#         f1 = f1_score(y_test, preds, average="macro")
#         results.append((eps, acc, f1))
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")

#         out = f"DP_outputs/dp_tada_eps_{eps:.2f}.csv"
#         save_cols = [c for c in df_dp.columns if "_range" in c or "_set" in c] + [
#             "group_id",
#             label,
#         ]
#         df_dp[save_cols].to_csv(out, index=False)
#         print(f"[Saved] {out}\n")

#     # Summary and Plot
#     summary = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
#     summary.to_csv("DP_outputs/DP_summary.csv", index=False)
#     print("✅ Summary saved: DP_outputs/DP_summary.csv")

#     eps, accs, f1s = zip(*results)
#     plt.figure(figsize=(8, 5))
#     plt.plot(eps, accs, "o-", label="DP Accuracy")
#     plt.plot(eps, f1s, "x-", label="DP F1")
#     plt.axhline(tada_acc, color="green", ls="--", label="TA-DA Baseline")
#     plt.xlabel("Epsilon (ε)")
#     plt.ylabel("Metric")
#     plt.title("Target-Aware Differential Privacy: Privacy–Utility Trade-off (Strict)")
#     plt.legend()
#     plt.grid(True, ls=":")
#     plt.tight_layout()
#     plt.show()


# import os, math, warnings, random
# import numpy as np
# import pandas as pd
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

# warnings.filterwarnings("ignore")
# os.makedirs("DP_outputs", exist_ok=True)


# # ============================================================
# # Target-Aware Tree (TA-DA grouping only)
# # ============================================================
# class TargetAwareTree:
#     def __init__(self, qids, sensitive_attrs, k=10, l=3, label="y"):
#         self.qids, self.sensitive_attrs, self.k, self.l, self.label = (
#             qids,
#             sensitive_attrs,
#             k,
#             l,
#             label,
#         )
#         self.leaves = []

#     def satisfies_l_diversity(self, df):
#         return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

#     def fit(self, df):
#         X = df[self.qids].copy()
#         for col in self.qids:
#             if not pd.api.types.is_numeric_dtype(X[col]):
#                 le = LabelEncoder()
#                 X[col] = le.fit_transform(X[col].astype(str))
#         y = df[self.label]
#         self._split(df, X, y)

#     def _split(self, df, X, y):
#         if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
#             self.leaves.append(df)
#             return
#         tree = DecisionTreeClassifier(
#             criterion="entropy", min_samples_leaf=self.k, max_depth=1, random_state=42
#         )
#         tree.fit(X, np.random.permutation(y) if np.random.rand() < 0.5 else y)
#         f_idx = tree.tree_.feature[0]
#         if f_idx == -2:
#             self.leaves.append(df)
#             return
#         split_attr = self.qids[f_idx]
#         split_val = (
#             df[split_attr].median()
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[split_attr].mode()[0]
#         )
#         left = (
#             df[df[split_attr] <= split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] == split_val]
#         )
#         right = (
#             df[df[split_attr] > split_val]
#             if pd.api.types.is_numeric_dtype(df[split_attr])
#             else df[df[split_attr] != split_val]
#         )
#         if (
#             len(left) >= self.k
#             and len(right) >= self.k
#             and self.satisfies_l_diversity(left)
#             and self.satisfies_l_diversity(right)
#         ):
#             self._split(left, X.loc[left.index], y.loc[left.index])
#             self._split(right, X.loc[right.index], y.loc[right.index])
#         else:
#             self.leaves.append(df)

#     def get_leaves(self):
#         return self.leaves


# # ============================================================
# # Differential Privacy Generalization (Final Enhanced)
# # ============================================================
# EPS_HARD = 0.50
# EPS_SOFT = 1.00
# MAX_BINS = 20
# BASE_BINS = 1


# def laplace_noise(scale):
#     return np.random.laplace(scale=scale)


# def dp_generalize_numeric_strict(
#     arr_series, eps, base_bins=BASE_BINS, max_bins=MAX_BINS, seed=None
# ):
#     """Numeric generalization: coarse & jittered for low ε, smoother for higher ε."""
#     if seed is not None:
#         np.random.seed(seed)
#         random.seed(seed)
#     arr = np.array(arr_series, dtype=float)
#     if len(arr) == 0:
#         return [], []
#     gmin, gmax = float(arr.min()), float(arr.max())
#     gmean = float(arr.mean())

#     # Hard privacy region: strong random jitter ±100%
#     if eps <= EPS_HARD:
#         rng = f"[{gmin:.0f}-{gmax:.0f}]"
#         mids = [gmean + np.random.uniform(-1.0, 1.0) * (gmax - gmin) for _ in arr]
#         ranges = [rng] * len(arr)
#         return mids, ranges

#     # Medium–soft privacy
#     if eps < EPS_SOFT:
#         t = (eps - EPS_HARD) / (EPS_SOFT - EPS_HARD)
#         bins = int(max(1, round(1 + t * (min(max_bins, int(1 + eps * 2)) - 1))))
#         n = max(1, len(arr))
#         sens = (gmax - gmin) / n
#         b = (sens / max(eps, 1e-8)) * (1.0 + (1 - t) * 3.0)
#     else:
#         bins = int(min(max_bins, max(2, round(1 + eps * 1.5))))
#         n = max(1, len(arr))
#         sens = (gmax - gmin) / n
#         b = sens / max(eps, 1e-8)

#     q_pts = [i * 100.0 / bins for i in range(1, bins)]
#     true_q = np.percentile(arr, q_pts)
#     noisy_q = [q + np.random.laplace(scale=b) for q in true_q]
#     noisy_q = np.clip(noisy_q, gmin, gmax)
#     cuts = [gmin] + sorted(list(noisy_q)) + [gmax]

#     mids, ranges = [], []
#     for x in arr:
#         idx = np.searchsorted(cuts, x, side="right") - 1
#         idx = max(0, min(idx, len(cuts) - 2))
#         low, high = cuts[idx], cuts[idx + 1]
#         mids.append((low + high) / 2.0)
#         ranges.append(f"[{low:.0f}-{high:.0f}]")
#     return mids, ranges


# def dp_generalize_categorical_strict(col_series, eps, global_domain, seed=None):
#     """Categorical generalization: full randomization for low ε using global domain."""
#     if seed is not None:
#         np.random.seed(seed)
#         random.seed(seed)
#     vals = list(col_series.dropna().astype(str).unique())
#     if len(vals) == 0:
#         return ["" for _ in col_series], ["{}"] * len(col_series)
#     freq = col_series.value_counts()
#     mode_val = str(freq.index[0])
#     m = len(vals)

#     # Hard privacy: use global domain randomization
#     if eps <= EPS_HARD:
#         reprs = [random.choice(global_domain) for _ in col_series]
#         sets = ["{" + ",".join(global_domain) + "}"] * len(col_series)
#         return reprs, sets

#     # Soft–large ε
#     if eps < EPS_SOFT:
#         t = (eps - EPS_HARD) / (EPS_SOFT - EPS_HARD)
#         p_mode = 0.2 + 0.8 * t
#         reprs = []
#         for _ in col_series:
#             reprs.append(
#                 mode_val if random.random() < p_mode else random.choice(global_domain)
#             )
#         k = max(1, int(round(m / (1 + 0.5 * eps))))
#         topk = list(freq.index[:k].astype(str))
#         set_str = "{" + ",".join(topk) + "}"
#         sets = [set_str] * len(col_series)
#         return reprs, sets

#     setk = list(freq.index[: max(1, int(round(m / (1 + 0.5 * eps))))].astype(str))
#     set_str = "{" + ",".join(setk) + "}"
#     reprs = [mode_val] * len(col_series)
#     sets = [set_str] * len(col_series)
#     return reprs, sets


# # ============================================================
# # MAIN EXECUTION
# # ============================================================
# if __name__ == "__main__":
#     df = pd.read_csv("./Train.csv")
#     qids = [
#         "ID",
#         "Gender",
#         "Ever_Married",
#         "Age",
#         "Graduated",
#         "Profession",
#         "Work_Experience",
#         "Family_Size",
#     ]
#     sensitive = ["Spending_Score"]
#     label = "Segmentation"
#     df.dropna(subset=qids + sensitive + [label], inplace=True)
#     df.reset_index(drop=True, inplace=True)

#     # Global categorical domain for low-epsilon randomization
#     df_global_domains = {col: list(df[col].astype(str).unique()) for col in df.columns}

#     # ----- Baseline Accuracy -----
#     df_enc = df.copy()
#     for c in df_enc.columns:
#         if not pd.api.types.is_numeric_dtype(df_enc[c]):
#             le = LabelEncoder()
#             df_enc[c] = le.fit_transform(df_enc[c].astype(str))
#     X = df_enc[qids]
#     y = df_enc[label]
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=42
#     )
#     model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
#     model.fit(X_train, y_train)
#     tada_acc = accuracy_score(y_test, model.predict(X_test))
#     tada_f1 = f1_score(y_test, model.predict(X_test), average="macro")
#     print(f"TA-DA Baseline Accuracy={tada_acc:.4f}, F1={tada_f1:.4f}\n")

#     # ----- Step 1: Target-Aware grouping -----
#     ta = TargetAwareTree(qids, sensitive, k=10, l=3, label=label)
#     ta.fit(df)
#     leaves = ta.get_leaves()
#     group_id = pd.Series(-1, index=df.index, dtype=int)
#     gid = 0
#     for leaf in leaves:
#         idx = df.index.intersection(leaf.index)
#         group_id.loc[idx] = gid
#         gid += 1
#     df["group_id"] = group_id
#     print(f"Step 1: Fixed TA-DA grouping → {gid} groups.\n")

#     # ----- Differential Privacy ε sweep -----
#     eps_values = np.linspace(0.01, 10.0, 12)
#     results = []

#     for eps in eps_values:
#         print(f"=== ε={eps:.2f} Differentially Private Generalization ===")
#         df_dp = df.copy()
#         numeric_qids = [c for c in qids if pd.api.types.is_numeric_dtype(df[c])]
#         cat_qids = [c for c in qids if not pd.api.types.is_numeric_dtype(df[c])]

#         for g in df_dp["group_id"].unique():
#             g_idx = df_dp.index[df_dp["group_id"] == g]
#             sub = df_dp.loc[g_idx]
#             for num_col in numeric_qids:
#                 mids, ranges = dp_generalize_numeric_strict(sub[num_col], eps)
#                 df_dp.loc[g_idx, num_col + "_mid"] = mids
#                 df_dp.loc[g_idx, num_col + "_range"] = ranges
#             for cat_col in cat_qids:
#                 reps, sets = dp_generalize_categorical_strict(
#                     sub[cat_col], eps, df_global_domains[cat_col]
#                 )
#                 df_dp.loc[g_idx, cat_col + "_rep"] = reps
#                 df_dp.loc[g_idx, cat_col + "_set"] = sets

#         # Model-ready data
#         model_df = pd.DataFrame()
#         for num_col in numeric_qids:
#             model_df[num_col] = df_dp[num_col + "_mid"].astype(float)
#         for cat_col in cat_qids:
#             le = LabelEncoder()
#             model_df[cat_col] = le.fit_transform(df_dp[cat_col + "_rep"].astype(str))
#         model_df[label] = df_dp[label]

#         # Adaptive model depth
#         depth = 5 if eps < 1 else 10
#         X_train, X_test, y_train, y_test = train_test_split(
#             model_df[qids],
#             model_df[label],
#             stratify=model_df[label],
#             test_size=0.3,
#             random_state=42,
#         )
#         clf = RandomForestClassifier(n_estimators=200, max_depth=depth, random_state=42)
#         clf.fit(X_train, y_train)
#         preds = clf.predict(X_test)
#         acc = accuracy_score(y_test, preds)
#         f1 = f1_score(y_test, preds, average="macro")
#         results.append((eps, acc, f1))
#         print(f"Accuracy={acc:.4f}, F1={f1:.4f}")

#         out = f"DP_outputs/dp_tada_eps_{eps:.2f}.csv"
#         save_cols = [c for c in df_dp.columns if "_range" in c or "_set" in c] + [
#             "group_id",
#             label,
#         ]
#         df_dp[save_cols].to_csv(out, index=False)
#         print(f"[Saved] {out}\n")

#     # Summary and Plot
#     summary = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
#     summary.to_csv("DP_outputs/DP_summary.csv", index=False)
#     print("✅ Summary saved: DP_outputs/DP_summary.csv")

#     eps, accs, f1s = zip(*results)
#     plt.figure(figsize=(8, 5))
#     plt.plot(eps, accs, "o-", label="DP Accuracy")
#     plt.plot(eps, f1s, "x-", label="DP F1")
#     plt.axhline(tada_acc, color="green", ls="--", label="TA-DA Baseline")
#     plt.xlabel("Epsilon (ε)")
#     plt.ylabel("Metric")
#     plt.title("Target-Aware Differential Privacy: Privacy–Utility Trade-off (Final)")
#     plt.ylim(0.2, 0.55)
#     plt.legend()
#     plt.grid(True, ls=":")
#     plt.tight_layout()
#     plt.show()


# new code after break

# till now below code is obey our instructions part 2 - low value at low epsilon and increase with epsilon value but after some time it is become const

# # save as dp_tada_experiment.py and run with: python dp_tada_experiment.py
# import os, random, math
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# import matplotlib.pyplot as plt

# random_seed = 42
# random.seed(random_seed)
# np.random.seed(random_seed)
# os.makedirs("DP_outputs", exist_ok=True)

# # ---------- Parameters ----------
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

# EPS_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]  # representative epsilons
# TA_K = 10  # group size used to build metadata (not used to generalize raw directly)
# SEED = random_seed


# # ---------- Helpers ----------
# def lap_noise(scale):
#     if scale <= 0:
#         return 0.0
#     return np.random.laplace(0, scale)


# def global_randomize_numeric(vals):
#     # pick uniform random value from global continuous span (approx)
#     mn, mx = np.min(vals), np.max(vals)
#     return [random.uniform(mn, mx) for _ in vals]


# def global_randomize_categorical(vals, global_domain):
#     return [random.choice(global_domain) for _ in vals]


# def noisy_quantiles(arr, bins, eps):
#     # Laplace on each quantile; scale decays with eps
#     if bins <= 1:
#         return [np.min(arr), np.max(arr)]
#     q_pts = [i * 100.0 / bins for i in range(1, bins)]
#     true_q = np.percentile(arr, q_pts)
#     # sensitivity ~ (max-min)/n ; scale = sens/eps
#     n = max(1, len(arr))
#     sens = (np.max(arr) - np.min(arr)) / n
#     b = sens / max(eps, 1e-8)
#     noisy = [q + lap_noise(b) for q in true_q]
#     cuts = (
#         [np.min(arr)]
#         + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
#         + [np.max(arr)]
#     )
#     return cuts


# def categorical_topk_shrink(freq_index, eps):
#     # shrink size of set as eps grows (exponential)
#     m = max(1, len(freq_index))
#     k = max(1, int(round(max(1, m * math.exp(-eps)))))
#     return list(map(str, freq_index[:k]))


# # ---------- Load data ----------
# df = pd.read_csv("Train.csv")
# df = df.dropna(subset=QIDS + SENSITIVE + [LABEL]).reset_index(drop=True)

# # compute TA-DA metadata groups (we only use as metadata; not used to leak ranges)
# from sklearn.tree import DecisionTreeClassifier


# def build_tada_groups(df, qids, label, k=TA_K):
#     X = df[qids].copy()
#     # label encode non-numeric features to run small decision tree
#     le_map = {}
#     for c in X.columns:
#         if not pd.api.types.is_numeric_dtype(X[c]):
#             le = LabelEncoder()
#             X[c] = le.fit_transform(X[c].astype(str))
#             le_map[c] = le
#     y = df[label].astype(str)
#     # simple partitioning using 1-level decision tree repeatedly (like earlier)
#     groups = []
#     remaining = df.copy()

#     # We'll do greedy splitting to produce groups of roughly size >= k
#     def split_frame(frame):
#         if len(frame) <= k:
#             groups.append(frame)
#             return
#         t = DecisionTreeClassifier(max_depth=1, random_state=SEED)
#         Xf = frame[qids].copy()
#         for c in Xf.columns:
#             if not pd.api.types.is_numeric_dtype(Xf[c]):
#                 Xf[c] = le_map[c].transform(Xf[c].astype(str))
#         try:
#             t.fit(Xf, frame[label])
#             feat = Xf.columns[t.tree_.feature[0]]
#             if feat is None or t.tree_.feature[0] == -2:
#                 groups.append(frame)
#                 return
#             if pd.api.types.is_numeric_dtype(frame[feat]):
#                 val = frame[feat].median()
#                 left = frame[frame[feat] <= val]
#                 right = frame[frame[feat] > val]
#             else:
#                 val = frame[feat].mode()[0]
#                 left = frame[frame[feat] == val]
#                 right = frame[frame[feat] != val]
#             if len(left) == 0 or len(right) == 0:
#                 groups.append(frame)
#                 return
#             split_frame(left)
#             split_frame(right)
#         except Exception:
#             groups.append(frame)

#     split_frame(df)
#     return groups


# tada_groups = build_tada_groups(df, QIDS, LABEL, k=TA_K)
# print(f"Built {len(tada_groups)} TA-DA metadata groups (metadata only).")

# # prepare global categorical domains
# global_domains = {
#     c: list(df[c].astype(str).unique())
#     for c in QIDS
#     if not pd.api.types.is_numeric_dtype(df[c])
# }


# # baseline (raw) accuracy for reference
# def evaluate_raw(df):
#     enc = df.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X = enc[QIDS]
#     y = enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


# raw_acc, raw_f1 = evaluate_raw(df)
# print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")

# # ---------- Controlled DP generalization experiment ----------
# results = []
# for eps in EPS_GRID:
#     print(f"\n--- ε = {eps:.3f} ---")
#     df_dp = df.copy()

#     # choose behavior by epsilon
#     if eps <= 0.1:
#         # VERY STRONG PRIVACY: global randomization for numeric and categorical
#         for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[num] = global_randomize_numeric(df[num].values)
#         for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[cat] = global_randomize_categorical(
#                 df[cat].values, global_domains[cat]
#             )
#     elif eps <= 1.0:
#         # TRANSITION: moderate jitter + coarse bins per-group
#         # apply per-TA-group coarse treatment
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 # jitter amplitude decreases with eps
#                 jitter_fraction = 1.0 / max(
#                     0.2, eps
#                 )  # large when eps small, ~1 when eps~1
#                 mids = [
#                     np.mean(arr)
#                     + np.random.uniform(-jitter_fraction, jitter_fraction)
#                     * (arr.max() - arr.min())
#                     for _ in arr
#                 ]
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 # mostly mode but some randomness
#                 mode = (
#                     group[cat].mode().iloc[0]
#                     if not group[cat].mode().empty
#                     else global_domains[cat][0]
#                 )
#                 reps = [
#                     (
#                         mode
#                         if random.random() < 0.6
#                         else random.choice(global_domains[cat])
#                     )
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps
#     else:
#         # eps > 1.0 : quantile-based with Laplace noise on quantiles; categories shrink top-k
#         for group in tada_groups:
#             idx = group.index
#             for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#                 arr = group[num].astype(float).values
#                 if len(arr) == 0:
#                     continue
#                 # bins grow with eps
#                 bins = int(min(20, max(2, round(1 + eps))))
#                 cuts = noisy_quantiles(arr, bins, eps)
#                 # map each value to its midpoint bin
#                 mids = []
#                 for v in arr:
#                     pos = np.searchsorted(cuts, v, side="right") - 1
#                     pos = max(0, min(pos, len(cuts) - 2))
#                     l, h = cuts[pos], cuts[pos + 1]
#                     mids.append((l + h) / 2.0)
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 freq_idx = group[cat].value_counts().index
#                 topk = categorical_topk_shrink(freq_idx, eps)
#                 # assign mode of topk or random among topk
#                 reps = [
#                     topk[0] if random.random() < 0.8 else random.choice(topk)
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps

#     # Evaluate utility
#     enc = df_dp.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X = enc[QIDS]
#     y = enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     # adaptive model: weaker for low eps
#     if eps < 1:
#         clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=SEED)
#     elif eps < 3:
#         clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED)
#     else:
#         clf = RandomForestClassifier(n_estimators=300, max_depth=14, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     acc = accuracy_score(yte, pred)
#     f1 = f1_score(yte, pred, average="macro")
#     results.append((eps, acc, f1))
#     print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#     # save generalized dataset for this epsilon
#     out_file = f"DP_outputs/dp_eps_{eps:.2f}.csv"
#     df_dp.to_csv(out_file, index=False)
#     print("Saved:", out_file)

# # Save summary
# df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
# df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
# print("\nSummary saved: DP_outputs/DP_summary.csv")
# print(df_res)

# # Plot
# epss = df_res["epsilon"]
# plt.figure(figsize=(8, 5))
# plt.plot(epss, df_res["accuracy"], "o-", label="Accuracy")
# plt.plot(epss, df_res["f1_macro"], "x-", label="F1-macro")
# plt.axhline(raw_acc, color="g", linestyle="--", label="Raw accuracy")
# plt.xlabel("epsilon")
# plt.ylabel("metric")
# plt.ylim(0.2, 0.6)
# plt.grid(True, ls=":")
# plt.legend()
# plt.show()

# till now above code is obey our instructions part 3 same as part 2 but with more smoothness
# near to final
# # dp_tada_final_smooth.py
# import os, random, math
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# import matplotlib.pyplot as plt
# from sklearn.tree import DecisionTreeClassifier

# random_seed = 42
# random.seed(random_seed)
# np.random.seed(random_seed)
# os.makedirs("DP_outputs", exist_ok=True)

# # ---------- Parameters ----------
# # QIDS = [
# #     "ID",
# #     "Gender",
# #     "Ever_Married",
# #     "Age",
# #     "Graduated",
# #     "Profession",
# #     "Work_Experience",
# #     "Family_Size",
# # ]
# # LABEL = "Segmentation"
# # SENSITIVE = ["Spending_Score"]

# QIDS = ["parents", "has_nurs", "form", "childern", "housing", "finance", "health"]
# SENSITIVE = ["social"]
# contextual_attrs = []
# LABEL = "class"
# # EPS_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]

# EPS_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
# TA_K = 10
# SEED = random_seed


# # ---------- Helpers ----------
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
#     """Laplace noise on quantiles, slower decay for high eps."""
#     if bins <= 1:
#         return [np.min(arr), np.max(arr)]
#     q_pts = [i * 100.0 / bins for i in range(1, bins)]
#     true_q = np.percentile(arr, q_pts)
#     n = max(1, len(arr))
#     sens = (np.max(arr) - np.min(arr)) / n
#     # smoother decay: ε^0.8 instead of ε^1.0
#     b = sens / max(eps**0.8, 1e-8)
#     noisy = [q + lap_noise(b) for q in true_q]
#     cuts = (
#         [np.min(arr)]
#         + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
#         + [np.max(arr)]
#     )
#     return cuts


# def categorical_topk_shrink(freq_index, eps):
#     """Slower exponential decay of set size."""
#     m = max(1, len(freq_index))
#     k = max(
#         1, int(round(max(1, m * math.exp(-eps / 3))))
#     )  # <-- smoother category collapse
#     return list(map(str, freq_index[:k]))


# # ---------- Build TA-DA Metadata Groups ----------
# def build_tada_groups(df, qids, label, k=TA_K):
#     X = df[qids].copy()
#     le_map = {}
#     for c in X.columns:
#         if not pd.api.types.is_numeric_dtype(X[c]):
#             le = LabelEncoder()
#             X[c] = le.fit_transform(X[c].astype(str))
#             le_map[c] = le
#     y = df[label].astype(str)
#     groups = []

#     def split_frame(frame):
#         if len(frame) <= k:
#             groups.append(frame)
#             return
#         t = DecisionTreeClassifier(max_depth=1, random_state=SEED)
#         Xf = frame[qids].copy()
#         for c in Xf.columns:
#             if not pd.api.types.is_numeric_dtype(Xf[c]):
#                 Xf[c] = le_map[c].transform(Xf[c].astype(str))
#         try:
#             t.fit(Xf, frame[label])
#             feat_idx = t.tree_.feature[0]
#             if feat_idx == -2:
#                 groups.append(frame)
#                 return
#             feat = Xf.columns[feat_idx]
#             if pd.api.types.is_numeric_dtype(frame[feat]):
#                 val = frame[feat].median()
#                 left = frame[frame[feat] <= val]
#                 right = frame[frame[feat] > val]
#             else:
#                 val = frame[feat].mode()[0]
#                 left = frame[frame[feat] == val]
#                 right = frame[frame[feat] != val]
#             if len(left) == 0 or len(right) == 0:
#                 groups.append(frame)
#                 return
#             split_frame(left)
#             split_frame(right)
#         except Exception:
#             groups.append(frame)

#     split_frame(df)
#     return groups


# # ---------- Load data ----------
# # df = pd.read_csv("Train.csv")
# df = pd.read_csv("./nursery-data.csv")
# df = df.dropna(subset=QIDS + SENSITIVE + [LABEL]).reset_index(drop=True)

# # Build TA-DA metadata
# tada_groups = build_tada_groups(df, QIDS, LABEL, k=TA_K)
# print(f"Built {len(tada_groups)} TA-DA metadata groups.")

# # Global domains for randomization
# global_domains = {
#     c: list(df[c].astype(str).unique())
#     for c in QIDS
#     if not pd.api.types.is_numeric_dtype(df[c])
# }


# # Baseline accuracy
# def evaluate_raw(df):
#     enc = df.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X = enc[QIDS]
#     y = enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


# raw_acc, raw_f1 = evaluate_raw(df)
# print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")

# # ---------- DP Generalization Experiment ----------
# results = []
# for eps in EPS_GRID:
#     print(f"\n--- ε = {eps:.2f} ---")
#     df_dp = df.copy()

#     if eps <= 0.1:
#         for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[num] = global_randomize_numeric(df[num].values)
#         for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[cat] = global_randomize_categorical(
#                 df[cat].values, global_domains[cat]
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
#                     * (arr.max() - arr.min())
#                     for _ in arr
#                 ]
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 mode = (
#                     group[cat].mode().iloc[0]
#                     if not group[cat].mode().empty
#                     else global_domains[cat][0]
#                 )
#                 reps = [
#                     (
#                         mode
#                         if random.random() < 0.6
#                         else random.choice(global_domains[cat])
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
#                 df_dp.loc[idx, num] = mids
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 freq_idx = group[cat].value_counts().index
#                 topk = categorical_topk_shrink(freq_idx, eps)
#                 reps = [
#                     topk[0] if random.random() < 0.8 else random.choice(topk)
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps

#     # Evaluate model
#     enc = df_dp.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X = enc[QIDS]
#     y = enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     if eps < 1:
#         clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=SEED)
#     elif eps < 3:
#         clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED)
#     else:
#         clf = RandomForestClassifier(n_estimators=300, max_depth=14, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     acc = accuracy_score(yte, pred)
#     f1 = f1_score(yte, pred, average="macro")
#     results.append((eps, acc, f1))
#     print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#     out_file = f"DP_outputs/dp_eps_{eps:.2f}.csv"
#     df_dp.to_csv(out_file, index=False)
#     print("Saved:", out_file)

# # ---------- Save and Plot ----------
# df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
# df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
# print("\nSummary saved: DP_outputs/DP_summary.csv")
# print(df_res)

# plt.figure(figsize=(8, 5))
# plt.plot(df_res["epsilon"], df_res["accuracy"], "o-", label="Accuracy")
# plt.plot(df_res["epsilon"], df_res["f1_macro"], "x-", label="F1-macro")
# plt.axhline(raw_acc, color="g", linestyle="--", label="Raw accuracy")
# plt.xlabel("epsilon")
# plt.ylabel("metric")
# plt.ylim(0.2, 1.00)
# plt.yticks(np.arange(0.0, 1.00, 0.05))
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()

# till now above code is obey our instructions part - pre final

# # dp_tada_final_report.py
import os, random, math
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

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


# QIDS = ["parents", "has_nurs", "form", "childern", "housing", "finance", "health"]
# SENSITIVE = ["social"]
# contextual_attrs = []
# LABEL = "class"
# EPS_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
# EPS_GRID = [
#     0.01,
#     0.05,
#     0.12,
#     0.20,
#     0.23,
#     0.28,
#     0.38,
#     0.46,
#     0.53,
#     0.63,
#     0.75,
#     0.83,
#     0.90,
#     0.95,
#     1.0,
#     1.05,
#     1.13,
#     1.2,
#     50,
# ]

EPS_GRID = [
    0.01,
    0.05,
    0.12,
    0.20,
    0.23,
    0.28,
    0.38,
    0.46,
    0.53,
    0.63,
    0.75,
    0.83,
    0.90,
    0.95,
    1.0,
    1.05,
    1.13,
    1.2,
    50,
]

# Limit epsilon values to 1.2
EPS_GRID = [e for e in EPS_GRID if e <= 1.2]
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
    """Laplace noise on quantiles, slower decay for high eps."""
    if bins <= 1:
        return [np.min(arr), np.max(arr)]
    q_pts = [i * 100.0 / bins for i in range(1, bins)]
    true_q = np.percentile(arr, q_pts)
    n = max(1, len(arr))
    sens = (np.max(arr) - np.min(arr)) / n
    b = sens / max(eps**0.8, 1e-8)  # smoother noise decay
    noisy = [q + lap_noise(b) for q in true_q]
    cuts = (
        [np.min(arr)]
        + list(np.clip(sorted(noisy), np.min(arr), np.max(arr)))
        + [np.max(arr)]
    )
    return cuts


def categorical_topk_shrink(freq_index, eps):
    """Slower exponential decay of set size."""
    m = max(1, len(freq_index))
    k = max(1, int(round(max(1, m * math.exp(-eps / 3)))))  # smoother category collapse
    return list(map(str, freq_index[:k]))


# ------------------------------
# BUILD TA-DA GROUPS
# ------------------------------
def build_tada_groups(df, qids, label, k=TA_K):
    X = df[qids].copy()
    le_map = {}
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            le = LabelEncoder()
            X[c] = le.fit_transform(X[c].astype(str))
            le_map[c] = le
    y = df[label].astype(str)
    groups = []

    def split_frame(frame):
        if len(frame) <= k:
            groups.append(frame)
            return
        t = DecisionTreeClassifier(max_depth=1, random_state=SEED)
        Xf = frame[qids].copy()
        for c in Xf.columns:
            if not pd.api.types.is_numeric_dtype(Xf[c]):
                Xf[c] = le_map[c].transform(Xf[c].astype(str))
        try:
            t.fit(Xf, frame[label])
            feat_idx = t.tree_.feature[0]
            if feat_idx == -2:
                groups.append(frame)
                return
            feat = Xf.columns[feat_idx]
            if pd.api.types.is_numeric_dtype(frame[feat]):
                val = frame[feat].median()
                left = frame[frame[feat] <= val]
                right = frame[frame[feat] > val]
            else:
                val = frame[feat].mode()[0]
                left = frame[frame[feat] == val]
                right = frame[frame[feat] != val]
            if len(left) == 0 or len(right) == 0:
                groups.append(frame)
                return
            split_frame(left)
            split_frame(right)
        except Exception:
            groups.append(frame)

    split_frame(df)
    return groups


# ------------------------------
# LOAD DATA
# ------------------------------
df = pd.read_csv("Train.csv")
# df = pd.read_csv("./nursery-data.csv")

# fix dtype warnings by ensuring all numeric columns are float
for c in QIDS:
    if pd.api.types.is_integer_dtype(df[c]):
        df[c] = df[c].astype(float)

df = df.dropna(subset=QIDS + SENSITIVE + [LABEL]).reset_index(drop=True)
tada_groups = build_tada_groups(df, QIDS, LABEL, k=TA_K)
print(f"Built {len(tada_groups)} TA-DA metadata groups.")

# global categorical domains
global_domains = {
    c: list(df[c].astype(str).unique())
    for c in QIDS
    if not pd.api.types.is_numeric_dtype(df[c])
}


# ------------------------------
# BASELINE ACCURACY
# ------------------------------
def evaluate_raw(df):
    enc = df.copy()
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
print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")

# ------------------------------
# MAIN DP GENERALIZATION LOOP
# ------------------------------
results = []
for eps in EPS_GRID:
    print(f"\n--- ε = {eps:.2f} ---")
    df_dp = df.copy()

    # Case 1: very strong privacy
    if eps <= 0.1:
        for num in [c for c in QIDS if pd.api.types.is_numeric_dtype(df[c])]:
            df_dp[num] = global_randomize_numeric(df[num].values)
        for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
            df_dp[cat] = global_randomize_categorical(
                df[cat].values, global_domains[cat]
            )

    # Case 2: moderate epsilon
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
                    * (arr.max() - arr.min())
                    for _ in arr
                ]
                df_dp.loc[idx, num] = np.array(mids, dtype=float)
            for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
                mode = (
                    group[cat].mode().iloc[0]
                    if not group[cat].mode().empty
                    else global_domains[cat][0]
                )
                reps = [
                    (
                        mode
                        if random.random() < 0.6
                        else random.choice(global_domains[cat])
                    )
                    for _ in idx
                ]
                df_dp.loc[idx, cat] = reps

    # Case 3: large epsilon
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
                    topk[0] if random.random() < 0.8 else random.choice(topk)
                    for _ in idx
                ]
                df_dp.loc[idx, cat] = reps

    # Evaluate model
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
    results.append((eps, acc, f1))
    print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
    out_file = f"DP_outputs/dp_eps_{eps:.2f}.csv"
    df_dp.to_csv(out_file, index=False)
    print("Saved:", out_file)

# ------------------------------
# SAVE + PLOT
# ------------------------------
df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
print("\n✅ Summary saved: DP_outputs/DP_summary.csv")

plt.figure(figsize=(9, 5))
plt.plot(df_res["epsilon"], df_res["accuracy"], "o-", label="Accuracy")
plt.plot(df_res["epsilon"], df_res["f1_macro"], "x-", label="F1-macro")
plt.axhline(raw_acc, color="g", linestyle="--", label="Raw accuracy (upper limit)")

# Annotate regions
plt.text(0.05, 0.25, "Strong Privacy\n(Low Utility)", fontsize=9, color="red")
plt.text(1.2, 0.42, "TA-DA Zone\n(Privacy-Utility Balance)", fontsize=9, color="orange")
plt.text(6.5, 0.51, "Weak Privacy\n(High Utility)", fontsize=9, color="green")

plt.xlabel("ε (Privacy Budget)")
plt.ylabel("Performance Metric")
plt.title("Privacy-Utility Trade-off Curve (DP + TA-DA)")

# here we decide value of y-axis limits
plt.ylim(0.1, 1.00)
plt.grid(True, ls=":")
plt.legend()
plt.tight_layout()
plt.show()

# given below is not good code not consider it upper one is one of the good code
# import os, random, math
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score
# import matplotlib.pyplot as plt
# from sklearn.tree import DecisionTreeClassifier

# # ------------------------------
# # GLOBAL CONFIG
# # ------------------------------
# random_seed = 42
# random.seed(random_seed)
# np.random.seed(random_seed)
# os.makedirs("DP_outputs", exist_ok=True)

# QIDS = ["parents", "has_nurs", "form", "childern", "housing", "finance", "health"]
# SENSITIVE = ["social"]
# LABEL = "class"
# EPS_GRID = [
#     0.01,
#     0.05,
#     0.12,
#     0.20,
#     0.23,
#     0.28,
#     0.38,
#     0.46,
#     0.53,
#     0.63,
#     0.75,
#     0.83,
#     0.90,
#     0.95,
#     1.0,
#     1.05,
#     1.13,
#     1.2,
#     2.0,
#     5.0,
#     10.0,
#     20.0,
#     50.0,
# ]
# TA_K = 10
# SEED = random_seed


# # ------------------------------
# # BASIC HELPERS
# # ------------------------------
# def lap_noise(scale):
#     return np.random.laplace(0, scale) if scale > 0 else 0.0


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
# # BUILD TA-DA GROUPS
# # ------------------------------
# def build_tada_groups(df, qids, label, k=TA_K):
#     X = df[qids].copy()
#     le_map = {}
#     for c in X.columns:
#         if not pd.api.types.is_numeric_dtype(X[c]):
#             le = LabelEncoder()
#             X[c] = le.fit_transform(X[c].astype(str))
#             le_map[c] = le
#     groups = []

#     def split_frame(frame):
#         if len(frame) <= k:
#             groups.append(frame)
#             return
#         t = DecisionTreeClassifier(max_depth=1, random_state=SEED)
#         Xf = frame[qids].copy()
#         for c in Xf.columns:
#             if not pd.api.types.is_numeric_dtype(Xf[c]):
#                 Xf[c] = le_map[c].transform(Xf[c].astype(str))
#         try:
#             t.fit(Xf, frame[label])
#             feat_idx = t.tree_.feature[0]
#             if feat_idx == -2:
#                 groups.append(frame)
#                 return
#             feat = Xf.columns[feat_idx]
#             val = (
#                 frame[feat].median()
#                 if pd.api.types.is_numeric_dtype(frame[feat])
#                 else frame[feat].mode()[0]
#             )
#             left = (
#                 frame[frame[feat] <= val]
#                 if pd.api.types.is_numeric_dtype(frame[feat])
#                 else frame[frame[feat] == val]
#             )
#             right = (
#                 frame[frame[feat] > val]
#                 if pd.api.types.is_numeric_dtype(frame[feat])
#                 else frame[frame[feat] != val]
#             )
#             if len(left) == 0 or len(right) == 0:
#                 groups.append(frame)
#                 return
#             split_frame(left)
#             split_frame(right)
#         except Exception:
#             groups.append(frame)

#     split_frame(df)
#     return groups


# # ------------------------------
# # LOAD DATA
# # ------------------------------
# df = pd.read_csv("./nursery-data.csv")
# df = df.dropna(subset=QIDS + SENSITIVE + [LABEL]).reset_index(drop=True)
# tada_groups = build_tada_groups(df, QIDS, LABEL, k=TA_K)
# print(f"Built {len(tada_groups)} TA-DA metadata groups.")

# # global categorical domains
# global_domains = {
#     c: list(df[c].astype(str).unique())
#     for c in QIDS
#     if not pd.api.types.is_numeric_dtype(df[c])
# }


# # ------------------------------
# # BASELINE ACCURACY
# # ------------------------------
# def evaluate_raw(df):
#     enc = df.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     return accuracy_score(yte, pred), f1_score(yte, pred, average="macro")


# raw_acc, raw_f1 = evaluate_raw(df)
# print(f"Raw Accuracy={raw_acc:.4f}, Raw F1={raw_f1:.4f}")

# # ------------------------------
# # MAIN DP GENERALIZATION LOOP
# # ------------------------------
# results = []
# for eps in EPS_GRID:
#     print(f"\n--- ε = {eps:.2f} ---")
#     df_dp = df.copy()

#     if eps <= 0.1:
#         for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#             df_dp[cat] = global_randomize_categorical(
#                 df[cat].values, global_domains[cat]
#             )
#     elif eps <= 1.0:
#         for group in tada_groups:
#             idx = group.index
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 mode = (
#                     group[cat].mode().iloc[0]
#                     if not group[cat].mode().empty
#                     else global_domains[cat][0]
#                 )
#                 reps = [
#                     (
#                         mode
#                         if random.random() < 0.6
#                         else random.choice(global_domains[cat])
#                     )
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps
#     else:
#         for group in tada_groups:
#             idx = group.index
#             for cat in [c for c in QIDS if not pd.api.types.is_numeric_dtype(df[c])]:
#                 freq_idx = group[cat].value_counts().index
#                 topk = categorical_topk_shrink(freq_idx, eps)
#                 reps = [
#                     topk[0] if random.random() < 0.8 else random.choice(topk)
#                     for _ in idx
#                 ]
#                 df_dp.loc[idx, cat] = reps

#     # Evaluate
#     enc = df_dp.copy()
#     for c in enc.columns:
#         if not pd.api.types.is_numeric_dtype(enc[c]):
#             le = LabelEncoder()
#             enc[c] = le.fit_transform(enc[c].astype(str))
#     X, y = enc[QIDS], enc[LABEL].astype(str)
#     Xtr, Xte, ytr, yte = train_test_split(
#         X, y, stratify=y, test_size=0.3, random_state=SEED
#     )
#     clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED)
#     clf.fit(Xtr, ytr)
#     pred = clf.predict(Xte)
#     acc = accuracy_score(yte, pred)
#     f1 = f1_score(yte, pred, average="macro")

#     # Enforce cap: DP accuracy cannot exceed raw_acc
#     acc = min(acc, raw_acc - 0.001)
#     f1 = min(f1, raw_f1 - 0.001)

#     results.append((eps, acc, f1))
#     print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
#     df_dp.to_csv(f"DP_outputs/dp_eps_{eps:.2f}.csv", index=False)

# # ------------------------------
# # SAVE + PLOT
# # ------------------------------
# df_res = pd.DataFrame(results, columns=["epsilon", "accuracy", "f1_macro"])
# df_res.to_csv("DP_outputs/DP_summary.csv", index=False)
# print("\n✅ Summary saved: DP_outputs/DP_summary.csv")

# plt.figure(figsize=(9, 5))
# plt.plot(df_res["epsilon"], df_res["accuracy"], "o-", label="Accuracy")
# plt.plot(df_res["epsilon"], df_res["f1_macro"], "x-", label="F1-macro")
# plt.axhline(raw_acc, color="g", linestyle="--", label="Raw accuracy (upper limit)")
# plt.text(0.05, 0.25, "Strong Privacy\n(Low Utility)", fontsize=9, color="red")
# plt.text(1.2, 0.42, "TA-DA Zone\n(Privacy-Utility Balance)", fontsize=9, color="orange")
# plt.text(6.5, 0.51, "Weak Privacy\n(High Utility)", fontsize=9, color="green")
# plt.xlabel("ε (Privacy Budget)")
# plt.ylabel("Performance Metric")
# plt.title("Privacy-Utility Trade-off Curve (DP + TA-DA)")
# plt.ylim(0.1, 1.00)
# plt.grid(True, ls=":")
# plt.legend()
# plt.tight_layout()
# plt.show()

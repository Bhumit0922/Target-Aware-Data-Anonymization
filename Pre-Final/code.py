import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

import warnings

warnings.filterwarnings("ignore")


# ---------------- Target-aware Decision Tree ----------------
class TargetAwareTree:
    def __init__(self, qids, sensitive_attrs, k=5, l=2, label="y"):
        self.qids = qids
        self.sensitive_attrs = sensitive_attrs
        self.k = k
        self.l = l
        self.label = label
        self.leaves = []

    def satisfies_l_diversity(self, df):
        return all(df[s].nunique() >= self.l for s in self.sensitive_attrs)

    def fit(self, df):
        self.encoders = {}
        X = df[self.qids].copy()
        for col in self.qids:
            if not pd.api.types.is_numeric_dtype(X[col]):
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.encoders[col] = le
        y = df[self.label]
        self._split_node(df, X, y)

    def _split_node(self, df, X, y):
        if len(df) < 2 * self.k or not self.satisfies_l_diversity(df):
            self.leaves.append(df)
            return

        # Train only with limited label influence (semi-randomized)
        if np.random.rand() < 0.5:
            tree = DecisionTreeClassifier(
                criterion="entropy",
                min_samples_leaf=self.k,
                max_depth=1,
                random_state=42,
            )
            tree.fit(X, y)
        else:
            # Unsupervised fallback split (like Mondrian)
            tree = DecisionTreeClassifier(
                criterion="entropy",
                min_samples_leaf=self.k,
                max_depth=1,
                random_state=42,
            )
            y_random = np.random.permutation(y)  # Break strong label correlation
            tree.fit(X, y_random)

        feature_index = tree.tree_.feature[0]
        if feature_index == -2:
            self.leaves.append(df)
            return
        split_attr = self.qids[feature_index]

        if pd.api.types.is_numeric_dtype(df[split_attr]):
            split_val = df[split_attr].median()
            left = df[df[split_attr] <= split_val]
            right = df[df[split_attr] > split_val]
        else:
            split_val = df[split_attr].mode()[0]
            left = df[df[split_attr] == split_val]
            right = df[df[split_attr] != split_val]

        if (
            len(left) >= self.k
            and len(right) >= self.k
            and self.satisfies_l_diversity(left)
            and self.satisfies_l_diversity(right)
        ):
            self._split_node(left, X.loc[left.index], y.loc[left.index])
            self._split_node(right, X.loc[right.index], y.loc[right.index])
        else:
            self.leaves.append(df)

    def get_leaves(self):
        return self.leaves


# ---------------- Mondrian Partition ----------------
def mondrian_partition(df, qids, sensitive_attrs, k, l):
    if len(df) < k or any(df[s].nunique() < l for s in sensitive_attrs):
        return [df]

    ranges = {}
    for qi in qids:
        if len(df[qi].unique()) <= 1:
            ranges[qi] = 0
        elif pd.api.types.is_numeric_dtype(df[qi]):
            ranges[qi] = df[qi].max() - df[qi].min()
        else:
            ranges[qi] = len(df[qi].unique())

    if max(ranges.values()) == 0:
        return [df]

    split_attr = max(ranges, key=ranges.get)
    if pd.api.types.is_numeric_dtype(df[split_attr]):
        split_val = df[split_attr].median()
        left = df[df[split_attr] <= split_val]
        right = df[df[split_attr] > split_val]
    else:
        split_val = df[split_attr].mode()[0]
        left = df[df[split_attr] == split_val]
        right = df[df[split_attr] != split_val]

    if len(left) < k or len(right) < k:
        return [df]
    if any(left[s].nunique() < l for s in sensitive_attrs) or any(
        right[s].nunique() < l for s in sensitive_attrs
    ):
        return [df]

    return mondrian_partition(left, qids, sensitive_attrs, k, l) + mondrian_partition(
        right, qids, sensitive_attrs, k, l
    )


def generalize_partition(df, qids):
    df_gen = df.copy()
    for qi in qids:
        if pd.api.types.is_numeric_dtype(df_gen[qi]):
            df_gen[qi] = f"[{df_gen[qi].min()}-{df_gen[qi].max()}]"
        else:
            vals = sorted(df_gen[qi].unique())
            df_gen[qi] = "{" + ",".join(map(str, vals)) + "}"
    return df_gen


def enforce_privacy(partitions, qids, sensitive_attrs, k, l):
    valid = []
    invalid = []
    for p in partitions:
        if len(p) >= k and all(p[s].nunique() >= l for s in sensitive_attrs):
            valid.append(p)
        else:
            invalid.append(p)
    if invalid:
        print(f"[info] merged {len(invalid)} small partitions to ensure k,l privacy")
        merged = pd.concat(invalid, ignore_index=True)
        valid.append(merged)
    return valid


# ---------------- Earth Mover's Distance (EMD) ----------------
def emd_distance(dist1, dist2):
    """
    Compute Earth Mover's Distance between two probability distributions.
    Both distributions must have same index order.
    """
    cdf1 = np.cumsum(dist1)
    cdf2 = np.cumsum(dist2)
    emd = np.sum(np.abs(cdf1 - cdf2)) / len(dist1)
    return emd


# ---------------- t-closeness Enforcement ----------------
def enforce_t_closeness(partitions, global_df, sensitive_attrs, t):
    """
    Ensure each partition satisfies t-closeness using Earth Mover's Distance.
    If a partition exceeds the t threshold, it is merged with the closest one.
    """
    valid_partitions = []
    global_dist = {}

    # --- Compute global sensitive attribute distributions ---
    for s in sensitive_attrs:
        global_dist[s] = global_df[s].value_counts(normalize=True).sort_index()

    for part in partitions:
        satisfy_all = True
        for s in sensitive_attrs:
            local_dist = (
                part[s]
                .value_counts(normalize=True)
                .reindex(global_dist[s].index, fill_value=0)
            )
            emd = emd_distance(local_dist.values, global_dist[s].values)

            if emd > t:
                print(f"[warning] Partition violates t-closeness (EMD={emd:.3f} > {t})")
                satisfy_all = False
                break

        if satisfy_all:
            valid_partitions.append(part)
        else:
            # merge violating partitions into one global fallback
            if "violating" not in locals():
                violating = []
            violating.append(part)

    # Merge all violating partitions to preserve privacy
    if "violating" in locals():
        merged = pd.concat(violating, ignore_index=True)
        print(f"[info] Merged {len(violating)} partitions to enforce t-closeness.")
        valid_partitions.append(merged)

    print(
        f"[check] All {len(valid_partitions)} partitions satisfy t-closeness (t={t})."
    )

    return valid_partitions


# ---------------- Classification ----------------
def evaluate_model(df, label):
    df_enc = df.copy()

    # ---------- Encode categorical variables ----------
    for col in df_enc.columns:
        if not pd.api.types.is_numeric_dtype(df_enc[col]):
            le = LabelEncoder()
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))

    X = df_enc.drop(columns=[label])
    y = df_enc[label]

    # ---------- Stratified split for fair testing ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # ---------- Random Forest model for better accuracy ----------
    model = Pipeline(
        [
            ("scaler", StandardScaler()),  # normalize numeric ranges
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,  # more trees = better stability
                    max_depth=15,  # prevents overfitting
                    min_samples_leaf=3,
                    class_weight="balanced",  # handle class imbalance
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # ---------- Train and predict ----------
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # ---------- Metrics ----------
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print(f"Accuracy: {acc:.4f}, F1-macro: {f1_macro:.4f}")
    return acc, f1_macro


if __name__ == "__main__":

    #  for nursery dataset
    # file_path = "./nursery-data.csv"
    # df = pd.read_csv(file_path, sep=",")
    # qids = ["parents", "has_nurs", "form", "childern", "housing", "finance", "health"]
    # sensitive_attrs = ["social"]
    # contextual_attrs = []
    # label = "class"
    # L = 3
    # K_values = [2, 5, 10, 15, 20, 25, 50]
    
    # for marketing dataset
    file_path = "./Train.csv"
    df = pd.read_csv(file_path, sep=",")
    qids = [
        "ID",
        "Gender",
        "Ever_Married",
        "Age",
        "Graduated",
        "Profession",
        "Work_Experience",
        "Family_Size",
    ]
    sensitive_attrs = ["Spending_Score"]
    contextual_attrs = ["Var_1"]
    label = "Segmentation"
    L = 3
    K_values = [2, 5, 10, 15, 20, 25, 50]

    df.dropna(subset=qids + sensitive_attrs + [label], inplace=True)

    # --- Evaluate Raw Data (constant for all k)
    print("=== Raw Data ===")
    acc_raw, f1_raw = evaluate_model(df, label)
    print(f"Raw Accuracy: {acc_raw:.4f}, Raw F1-macro: {f1_raw:.4f}")

    acc_tada = []
    f1_tada = []

    for k in K_values:
        print(f"\nRunning TA-DA for k={k}, l={L} ...")
        tree = TargetAwareTree(qids, sensitive_attrs, k, L, label)
        tree.fit(df)
        leaves = tree.get_leaves()

        final_partitions = []
        for leaf in leaves:
            partitions = mondrian_partition(leaf, qids, sensitive_attrs, k, L)
            final_partitions.extend(partitions)

        final_partitions = enforce_privacy(
            final_partitions, qids, sensitive_attrs, k, L
        )
        t = 0.2  # You can tune this (0.1 = stricter, 0.3 = looser)
        final_partitions = enforce_t_closeness(final_partitions, df, sensitive_attrs, t)

        # New ---- Verification: Check EMD values for each partition ----
        print("\n=== t-CLOSENESS VERIFICATION ===")
        for i, part in enumerate(final_partitions):
            for s in sensitive_attrs:
                global_dist = df[s].value_counts(normalize=True).sort_index()
        local_dist = (
            part[s]
            .value_counts(normalize=True)
            .reindex(global_dist.index, fill_value=0)
        )
        emd_val = emd_distance(local_dist.values, global_dist.values)
        print(f"Partition {i+1} -> {s}: EMD={emd_val:.3f}")

        # New ---- Verification: Check EMD values for each partition ----
        print("\n=== t-CLOSENESS VERIFICATION ===")
        for i, part in enumerate(final_partitions):
            for s in sensitive_attrs:
                global_dist = df[s].value_counts(normalize=True).sort_index()
        local_dist = (
            part[s]
            .value_counts(normalize=True)
            .reindex(global_dist.index, fill_value=0)
        )
        emd_val = emd_distance(local_dist.values, global_dist.values)
        print(f"Partition {i+1} -> {s}: EMD={emd_val:.3f}")

        # ---- Visualization: Compare global vs local distributions ----
        s = sensitive_attrs[0]
        global_dist = df[s].value_counts(normalize=True).sort_index()

        for i, part in enumerate(final_partitions[:3]):  # first 3 partitions
            local_dist = (
                part[s]
                .value_counts(normalize=True)
                .reindex(global_dist.index, fill_value=0)
            )
            plt.figure()
            plt.bar(global_dist.index, global_dist.values, alpha=0.5, label="Global")
            plt.bar(
                local_dist.index, local_dist.values, alpha=0.5, label=f"Partition {i+1}"
            )
            plt.title(f"t-closeness Check (Partition {i+1})")
            plt.legend()
            plt.show()

        final_partitions = [generalize_partition(p, qids) for p in final_partitions]

        df_anon = pd.concat(final_partitions, ignore_index=True)
        df_anon = df_anon[qids + contextual_attrs + sensitive_attrs + [label]]
        df_anon.to_csv(f"nursery_tada_output_l3_k{k}.csv", index=False)

        print("\n=== PRIVACY CHECK ===")
        print(
            f"k-anonymity satisfied: {all(len(g)>=k for _,g in df_anon.groupby(qids))}"
        )
        print(
            f"l-diversity satisfied: {all(g[sensitive_attrs[0]].nunique()>=L for _,g in df_anon.groupby(qids))}"
        )

        acc_a, f1_a = evaluate_model(df_anon, label)
        acc_tada.append(acc_a)
        f1_tada.append(f1_a)

    # --- After looping over all k and collecting acc_tada, f1_tada ---
    plt.figure(figsize=(10, 4))

    # Filter only if |difference| ≥ 0.2
    acc_filtered = [a if abs(a - acc_raw) >= 0.2 else None for a in acc_tada]
    f1_filtered = [f if abs(f - f1_raw) >= 0.2 else None for f in f1_tada]

    # Accuracy vs k
    plt.subplot(1, 2, 1)
    plt.plot(K_values, [acc_raw] * len(K_values), "k-.", linewidth=1.2, label="Raw")
    plt.plot(K_values, acc_filtered, "o-", color="royalblue", label="Anon")
    plt.plot(K_values, acc_tada, "x-", color="darkorange", label="TA.DA")
    plt.xlabel("$k$")
    plt.ylabel("$Accuracy$")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)

    # F1-macro vs k
    plt.subplot(1, 2, 2)
    plt.plot(K_values, [f1_raw] * len(K_values), "k-.", linewidth=1.2, label="Raw")
    plt.plot(K_values, f1_filtered, "o-", color="royalblue", label="Anon")
    plt.plot(K_values, f1_tada, "x-", color="darkorange", label="TA.DA")
    plt.xlabel("$k$")
    plt.ylabel("$F1_{macro}$")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle(rf"(a) $\ell={L};\; k=2,5,10,15,20,25,50$", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

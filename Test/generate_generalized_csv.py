# import pandas as pd
# import numpy as np
# import os
# import random  # ✅ Add this line
# from tada_full_demo import TADA_K, TADA_L, ANON_K


# # ---- Generalization functions ----
# def generalize_numeric(series, k):
#     min_val, max_val = series.min(), series.max()
#     if min_val == max_val:
#         return f"[{int(round(min_val))}-{int(round(max_val))}]"

#     # Create k equal-width bins between min and max
#     bins = np.linspace(min_val, max_val, k + 1)

#     # Round bin edges to nearest integer for realistic values
#     bins = np.round(bins).astype(int)

#     labels = [f"[{bins[i]}-{bins[i+1]}]" for i in range(k)]

#     # Assign each value to one of the k intervals
#     return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


# def generalize_categorical(series, l):
#     unique_vals = sorted(series.dropna().unique())
#     generalized_set = []
#     for i in range(0, len(unique_vals), l):
#         subset = unique_vals[i : i + l]
#         generalized_set.extend(
#             [f'{{{",".join(map(str, subset))}}}'] * min(l, len(series))
#         )
#     return generalized_set[: len(series)]


# def generalize_dataframe(df, k, l, numeric_cols, categorical_cols):
#     generalized_df = df.copy()
#     for col in numeric_cols:
#         generalized_df[col] = generalize_numeric(generalized_df[col], k)
#     for col in categorical_cols:
#         generalized_df[col] = generalize_categorical(generalized_df[col], l)
#     return generalized_df


# def process_file(file_path, k, l):
#     df = pd.read_csv(file_path)
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_cols = df.select_dtypes(include=[object]).columns.tolist()
#     generalized_df = generalize_dataframe(df, k, l, numeric_cols, categorical_cols)
#     base_name = os.path.splitext(os.path.basename(file_path))[0]
#     output_file = f"{base_name}_k{k}_l{l}.csv"
#     generalized_df.to_csv(output_file, index=False)
#     print(f"✅ Generated file: {output_file}")


# # ---- MAIN ----
# if __name__ == "__main__":
#     files = ["anon_output.csv", "tada_output.csv"]

#     for file_path in files:
#         if os.path.exists(file_path):
#             if "tada" in file_path:
#                 process_file(file_path, TADA_K, TADA_L)
#             else:
#                 process_file(file_path, ANON_K, TADA_L)  # l optional but we use TADA_L
#         else:
#             print(f"❌ File not found: {file_path}")


# import pandas as pd
# import numpy as np
# import os
# from tada_full_demo import TADA_K, TADA_L, ANON_K  # import global k & l values


# # ---- Generalization functions ----
# def generalize_numeric(series, k):
#     min_val, max_val = series.min(), series.max()
#     if min_val == max_val:
#         return f"[{int(round(min_val))}-{int(round(max_val))}]"

#     # Create k equal-width bins between min and max
#     bins = np.linspace(min_val, max_val, k + 1)

#     # Round bin edges to nearest integer
#     bins = np.round(bins).astype(int)

#     # Ensure unique edges
#     bins = np.unique(bins)

#     # If fewer than 2 bins remain after rounding, return the same value for all
#     if len(bins) < 2:
#         return [f"[{int(round(min_val))}-{int(round(max_val))}]"] * len(series)

#     labels = [f"[{bins[i]}-{bins[i+1]}]" for i in range(len(bins) - 1)]

#     # Assign each value to one of the intervals
#     return pd.cut(
#         series, bins=bins, labels=labels, include_lowest=True, duplicates="drop"
#     )


# def generalize_categorical(series, l):
#     unique_vals = sorted(series.dropna().unique())
#     generalized_set = []
#     for i in range(0, len(unique_vals), l):
#         subset = unique_vals[i : i + l]
#         label = f'{{{",".join(map(str, subset))}}}'
#         generalized_set.extend([label] * min(l, len(series)))
#     return generalized_set[: len(series)]


# def generalize_dataframe(df, k, l, numeric_cols, categorical_cols):
#     generalized_df = df.copy()
#     for col in numeric_cols:
#         generalized_df[col] = generalize_numeric(generalized_df[col], k)
#     for col in categorical_cols:
#         generalized_df[col] = generalize_categorical(generalized_df[col], l)
#     return generalized_df


# def process_file(file_path, k, l):
#     df = pd.read_csv(file_path)
#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#     categorical_cols = df.select_dtypes(include=[object]).columns.tolist()
#     generalized_df = generalize_dataframe(df, k, l, numeric_cols, categorical_cols)
#     base_name = os.path.splitext(os.path.basename(file_path))[0]
#     output_file = f"{base_name}_k{k}_l{l}.csv"
#     generalized_df.to_csv(output_file, index=False)
#     print(f"✅ Generated file: {output_file}")


# # ---- MAIN ----
# if __name__ == "__main__":
#     files = ["anon_output.csv", "tada_output.csv"]

#     for file_path in files:
#         if os.path.exists(file_path):
#             if "tada" in file_path:
#                 process_file(file_path, TADA_K, TADA_L)
#             else:
#                 process_file(file_path, ANON_K, TADA_L)  # use same L for simplicity
#         else:
#             print(f"❌ File not found: {file_path}")



import pandas as pd
import numpy as np
import os
from tada_full_demo import TADA_K, TADA_L, ANON_K

# ---- Generalization functions ----
def generalize_numeric(series, k):
    min_val, max_val = series.min(), series.max()
    if min_val == max_val:
        return pd.Series([int(round(min_val))]*len(series))

    bins = np.linspace(min_val, max_val, k+1)
    bins = np.unique(np.round(bins).astype(int))
    if len(bins) < 2:
        bins = np.array([int(min_val), int(max_val)])
    labels = [f"[{bins[i]}-{bins[i+1]}]" for i in range(len(bins)-1)]
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)

def generalize_categorical(series, l):
    unique_vals = sorted(series.dropna().unique())
    generalized_set = []
    for i in range(0, len(unique_vals), l):
        subset = unique_vals[i:i+l]
        generalized_set.extend([f'{{{",".join(map(str, subset))}}}'] * min(l, len(series)))
    return generalized_set[:len(series)]

def generalize_dataframe(df, k, l, numeric_cols, categorical_cols):
    generalized_df = df.copy()
    for col in numeric_cols:
        generalized_df[col] = generalize_numeric(generalized_df[col], k)
    for col in categorical_cols:
        generalized_df[col] = generalize_categorical(generalized_df[col], l)
    return generalized_df

def process_file(file_path, k, l):
    df = pd.read_csv(file_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=[object]).columns.tolist()
    generalized_df = generalize_dataframe(df, k, l, numeric_cols, categorical_cols)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_file = f"{base_name}_k{k}_l{l}.csv"
    generalized_df.to_csv(output_file, index=False)
    print(f"✅ Generated file: {output_file}")

# ---- MAIN ----
if __name__ == "__main__":
    files = ["anon_output.csv", "tada_output.csv"]
    for file_path in files:
        if os.path.exists(file_path):
            if "tada" in file_path:
                process_file(file_path, TADA_K, TADA_L)
            else:
                process_file(file_path, ANON_K, TADA_L)
        else:
            print(f"❌ File not found: {file_path}")

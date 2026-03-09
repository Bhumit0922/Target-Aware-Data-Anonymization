# # ------------------------------------------------------------
# # File: phase4_visualization.py
# # Purpose: Visualize Raw, Anon, and TA-DA results from Phase 4
# # Input: phase4_metrics.csv
# # Output: phase4_comparison.png
# # ------------------------------------------------------------

# import pandas as pd
# import matplotlib.pyplot as plt
# import os

# # --- Step 1: Load the metrics ---
# file_path = "phase4_metrics.csv"

# if not os.path.exists(file_path):
#     print("❌ phase4_metrics.csv not found! Run phase4_evaluation.py first.")
#     exit()

# df = pd.read_csv(file_path, index_col=0)
# print("✅ Metrics file loaded successfully!")
# print(df, "\n")

# # --- Step 2: Plot Setup ---
# plt.figure(figsize=(10, 6))
# metrics = ["Accuracy", "Precision", "Recall", "F1"]
# x = range(len(metrics))

# # --- Step 3: Plot bars for each dataset ---
# bar_width = 0.25
# colors = ["#007acc", "#f39c12", "#27ae60"]

# for i, dataset in enumerate(df.index):
#     plt.bar(
#         [p + i * bar_width for p in x],
#         df.loc[dataset, metrics],
#         width=bar_width,
#         label=dataset,
#         color=colors[i % len(colors)],
#     )

# # --- Step 4: Formatting ---
# plt.xlabel("Metrics", fontsize=12, fontweight="bold")
# plt.ylabel("Score", fontsize=12, fontweight="bold")
# plt.title(
#     "Performance Comparison: Raw vs Anon vs TA-DA", fontsize=14, fontweight="bold"
# )
# plt.xticks([p + bar_width for p in x], metrics, fontsize=11)
# plt.ylim(0, 1.0)
# plt.legend()

# # --- Step 5: Save and show ---
# plt.tight_layout()
# out_path = "phase4_comparison.png"
# plt.savefig(out_path, dpi=300)
# print(f"✅ Visualization saved ➜ {os.path.abspath(out_path)}")
# plt.show()


# new visualization
# ------------------------------------------------------------
# File: phase4_visualization_metrics_plot.py
# Purpose: Plot Accuracy and F1 vs k from phase4_metrics_all.csv
# Input: phase4_metrics_all.csv
# Output: phase4_accuracy_vs_k.png, phase4_f1_vs_k.png
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt

# --- Load metrics ---
file_path = "phase4_metrics_all.csv"
df = pd.read_csv(file_path)

print(f"✅ Loaded {file_path}")
print(df.head())

# --- Plot Accuracy vs k ---
plt.figure(figsize=(8, 5))
plt.plot(df["k"], df["RAW_Acc"], marker="o", label="RAW")
plt.plot(df["k"], df["ANON_Acc"], marker="o", label="ANON")
plt.plot(df["k"], df["TADA_Acc"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("Accuracy")
plt.title("Accuracy vs k (l constant)")
plt.legend()
plt.grid(True)
plt.savefig("phase4_accuracy_vs_k.png", dpi=300, bbox_inches="tight")
plt.show()

# --- Plot F1 vs k ---
plt.figure(figsize=(8, 5))
plt.plot(df["k"], df["RAW_F1"], marker="o", label="RAW")
plt.plot(df["k"], df["ANON_F1"], marker="o", label="ANON")
plt.plot(df["k"], df["TADA_F1"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("F1 Macro")
plt.title("F1 Macro vs k (l constant)")
plt.legend()
plt.grid(True)
plt.savefig("phase4_f1_vs_k.png", dpi=300, bbox_inches="tight")
plt.show()

print("✅ Graphs saved: phase4_accuracy_vs_k.png & phase4_f1_vs_k.png")

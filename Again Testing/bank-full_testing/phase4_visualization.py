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




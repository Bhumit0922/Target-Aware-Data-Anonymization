# ------------------------------------------------------------
# File: plot_ari_nmi_vs_k.py
# Purpose: Plot ARI and NMI vs K for RAW, ANON, and TA-DA datasets
# Input: phase4_clustering_metrics.csv (contains columns: k, RAW_ARI, RAW_NMI, ANON_ARI, ANON_NMI, TA-DA_ARI, TA-DA_NMI)
# Output: ari_vs_k.png, nmi_vs_k.png
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt

# --- Step 1: Load metrics ---
metrics_path = "phase4_clustering_metrics.csv"  # your saved matrix CSV file
df = pd.read_csv(metrics_path)

# --- Step 2: Plot ARI vs K ---
plt.figure()
plt.plot(df["k"], df["RAW_ARI"], marker="o", label="RAW")
plt.plot(df["k"], df["ANON_ARI"], marker="o", label="ANON")
plt.plot(df["k"], df["TA-DA_ARI"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("ARI (Adjusted Rand Index)")
plt.title("ARI vs K (l = 2)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("ari_vs_k.png")
plt.show()

# --- Step 3: Plot NMI vs K ---
plt.figure()
plt.plot(df["k"], df["RAW_NMI"], marker="o", label="RAW")
plt.plot(df["k"], df["ANON_NMI"], marker="o", label="ANON")
plt.plot(df["k"], df["TA-DA_NMI"], marker="o", label="TA-DA")
plt.xlabel("k value")
plt.ylabel("NMI (Normalized Mutual Information)")
plt.title("NMI vs K (l = 2)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("nmi_vs_k.png")
plt.show()

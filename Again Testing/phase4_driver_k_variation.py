#  Master file to run the full pipeline for varying k values


# ------------------------------------------------------------
# File: phase4_driver_k_variation.py
# Purpose: Run the full pipeline for k in [2,5,10,15,25,50], l=2
# ------------------------------------------------------------

import os

k_values = [2, 5, 10, 15, 25, 50]
l = 2

for k in k_values:
    print(f"\n🚀 Running full pipeline for k={k}, l={l} ...")

    os.system(f"python phase2_partitioning.py {k} {l}")
    os.system(f"python phase3_classical_anon.py {k} {l}")
    os.system(f"python phase3_mondrian.py {k} {l}")
    os.system(f"python phase4_evaluation.py {k} {l}")

print("\n✅ All (k, l) runs complete! Results saved in phase4_metrics_all.csv")

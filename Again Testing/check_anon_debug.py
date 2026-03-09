import pandas as pd

df = pd.read_csv("bank_k_anon.csv")

print("✅ File loaded successfully.")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

if "y" in df.columns:
    print("\nUnique values in y column:")
    print(df["y"].unique()[:20])  # show first 20 unique label values
    print("\nValue counts:")
    print(df["y"].value_counts(dropna=False))
else:
    print("\n❌ Column 'y' not found in anonymized dataset.")

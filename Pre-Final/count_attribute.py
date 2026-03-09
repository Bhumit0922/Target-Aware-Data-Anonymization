import pandas as pd

# Load your raw dataset
# df_raw = pd.read_csv("nursery-data.csv")
df_raw = pd.read_csv("Train.csv")

# Count frequency of each value in the sensitive attribute
print("\n--- Sensitive attribute counts (RAW dataset) ---")
# print(df_raw["social"].value_counts())
print(df_raw["Spending_Score"].value_counts())

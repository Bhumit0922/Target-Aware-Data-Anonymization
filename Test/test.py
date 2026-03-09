from ucimlrepo import fetch_ucirepo
import pandas as pd

# Fetch Heart Disease dataset (ID = 45)
heart_disease = fetch_ucirepo(id=45)

# Features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Combine X and y into a single DataFrame
df = X.copy()
df['target'] = y

# Save to CSV
df.to_csv("heart_disease.csv", index=False)

print("Dataset saved as heart_disease.csv")

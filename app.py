import pandas as pd
from ucimlrepo import fetch_ucirepo 
import os

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# Fetch dataset 
dry_bean = fetch_ucirepo(id=602) 

# Get data as pandas dataframes
X = dry_bean.data.features 
y = dry_bean.data.targets 

# Combine X and y into a single dataframe
df = pd.concat([X, y], axis=1)

# Save to CSV
df.to_csv("data/train.csv", index=False)

print(f"✓ Dataset saved successfully!")
print(f"Shape: {df.shape}")
print(df.head())

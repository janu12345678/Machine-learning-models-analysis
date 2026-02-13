import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
import os
import pickle
warnings.filterwarnings('ignore')

# Create necessary directories
os.makedirs("data", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============== STEP 1: DATA LOADING & EXPLORATION ==============
print("=" * 80)
print("STEP 1: DATA LOADING & EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# Load data
df = pd.read_csv("data/train.csv")
print(f"\n✓ Data loaded successfully!")
print(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

# Display basic information
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- First Few Rows ---")
print(df.head())

print("\n--- Statistical Summary ---")
print(df.describe())

# Check for missing values
print("\n--- Missing Values ---")
missing_values = df.isnull().sum()
if missing_values.sum() == 0:
    print("✓ No missing values found!")
else:
    print(missing_values[missing_values > 0])

# Check data types
print("\n--- Data Types ---")
print(df.dtypes)

# Identify target variable (last column)
target_col = df.columns[-1]
feature_cols = df.columns[:-1]

print(f"\n✓ Target variable: {target_col}")
print(f"✓ Number of features: {len(feature_cols)}")
print(f"✓ Feature columns: {list(feature_cols)}")

# Class distribution
print(f"\n--- Class Distribution ---")
print(df[target_col].value_counts())
print(f"\nClass Distribution (%):")
print(df[target_col].value_counts(normalize=True) * 100)

# ============== STEP 2: DATA VISUALIZATION ==============
print("\n" + "=" * 80)
print("STEP 2: DATA VISUALIZATION")
print("=" * 80)

# Create visualizations directory if it doesn't exist
import os
if not os.path.exists("visualizations"):
    os.makedirs("visualizations")
    print("✓ Created 'visualizations' directory")

# 2.1 Class Distribution
plt.figure(figsize=(10, 5))
df[target_col].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
plt.title(f'Class Distribution - {target_col}', fontsize=14, fontweight='bold')
plt.xlabel('Class')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/01_class_distribution.png", dpi=300, bbox_inches='tight')
print("✓ Saved: 01_class_distribution.png")
plt.close()

# 2.2 Feature Distributions
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
n_features = len(numeric_cols)
n_cols = 3
n_rows = (n_features + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    axes[idx].hist(df[col], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Frequency')

for idx in range(len(numeric_cols), len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig("visualizations/02_feature_distributions.png", dpi=300, bbox_inches='tight')
print("✓ Saved: 02_feature_distributions.png")
plt.close()

# 2.3 Correlation Matrix
plt.figure(figsize=(12, 10))
correlation_matrix = df[feature_cols].corr()
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("visualizations/03_correlation_matrix.png", dpi=300, bbox_inches='tight')
print("✓ Saved: 03_correlation_matrix.png")
plt.close()

# ============== STEP 3: DATA PREPROCESSING ==============
print("\n" + "=" * 80)
print("STEP 3: DATA PREPROCESSING")
print("=" * 80)

# Create a copy for preprocessing
df_processed = df.copy()

# 3.1 Identify categorical and numerical columns
categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

print(f"\n✓ Categorical columns: {categorical_cols}")
print(f"✓ Numerical columns: {numerical_cols}")

# 3.2 Handle categorical variables (Encoding)
print("\n--- Encoding Categorical Variables ---")
label_encoders = {}

for col in categorical_cols:
    if col != target_col:  # Don't encode features yet, we'll handle target separately
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
        print(f"✓ Encoded {col}")

# Encode target variable
target_encoder = LabelEncoder()
df_processed[target_col] = target_encoder.fit_transform(df_processed[target_col])
print(f"✓ Encoded target variable: {target_col}")
print(f"  Class mapping: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

# 3.3 Check for outliers using IQR method
print("\n--- Outlier Detection (IQR Method) ---")
outlier_cols = []
for col in numerical_cols:
    Q1 = df_processed[col].quantile(0.25)
    Q3 = df_processed[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df_processed[(df_processed[col] < lower_bound) | (df_processed[col] > upper_bound)]
    if len(outliers) > 0:
        outlier_cols.append((col, len(outliers)))
        print(f"  {col}: {len(outliers)} outliers detected")

if not outlier_cols:
    print("✓ No significant outliers detected")

# 3.4 Feature Scaling
print("\n--- Feature Scaling ---")
scaler = StandardScaler()
X = df_processed[feature_cols]
y = df_processed[target_col]

X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

print(f"✓ Applied StandardScaler to features")
print(f"  Feature means after scaling: {X_scaled.mean().mean():.6f} (should be ~0)")
print(f"  Feature std after scaling: {X_scaled.std().mean():.6f} (should be ~1)")

# ============== STEP 4: TRAIN-TEST SPLIT ==============
print("\n" + "=" * 80)
print("STEP 4: TRAIN-TEST SPLIT")
print("=" * 80)

# Split data with stratification to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✓ Train set size: {X_train.shape[0]} samples ({X_train.shape[0]/len(X_scaled)*100:.1f}%)")
print(f"✓ Test set size: {X_test.shape[0]} samples ({X_test.shape[0]/len(X_scaled)*100:.1f}%)")

print(f"\n--- Training Set Class Distribution ---")
print(y_train.value_counts())

print(f"\n--- Test Set Class Distribution ---")
print(y_test.value_counts())

# Save preprocessed data for model training
print("\n--- Saving Processed Data ---")
train_data = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
test_data = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

train_data.to_csv("data/train_processed.csv", index=False)
test_data.to_csv("data/test_processed.csv", index=False)

print("✓ Saved: data/train_processed.csv")
print("✓ Saved: data/test_processed.csv")

# Save scaler and encoders for later use
import pickle

with open("data/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("✓ Saved: data/scaler.pkl")

with open("data/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
print("✓ Saved: data/label_encoders.pkl")

with open("data/target_encoder.pkl", "wb") as f:
    pickle.dump(target_encoder, f)
print("✓ Saved: data/target_encoder.pkl")

# ============== SUMMARY ==============
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"""
✓ Data Analysis Complete!

Dataset Summary:
  - Total samples: {len(df)}
  - Total features: {len(feature_cols)}
  - Target variable: {target_col}
  - Number of classes: {len(target_encoder.classes_)}

Preprocessing Summary:
  - Missing values: 0
  - Categorical columns encoded: {len(categorical_cols)}
  - Features scaled: Yes (StandardScaler)
  - Outliers: {len(outlier_cols)} columns with outliers detected
  
Data Split:
  - Training samples: {len(X_train)} ({len(X_train)/len(X_scaled)*100:.1f}%)
  - Test samples: {len(X_test)} ({len(X_test)/len(X_scaled)*100:.1f}%)

Output Files Generated:
  - Visualizations: /visualizations/ (3 plots)
  - Processed data: /data/train_processed.csv, test_processed.csv
  - Encoders & Scaler: /data/ (3 pickle files)

Next Steps:
  1. Run train.py to train 6 ML models
  2. Run evaluate.py to evaluate and compare models
  3. Run app.py with Streamlit for interactive dashboard
""")

print("=" * 80)

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (confusion_matrix, classification_report, 
                            roc_curve, auc, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Create necessary directories
os.makedirs("evaluation", exist_ok=True)

print("=" * 80)
print("MODEL EVALUATION & DETAILED ANALYSIS")
print("=" * 80)

# Load data
print("\n--- Loading Data ---")
train_data = pd.read_csv("data/train_processed.csv")
test_data = pd.read_csv("data/test_processed.csv")
results_df = pd.read_csv("model/model_results.csv", index_col=0)

target_col = train_data.columns[-1]
feature_cols = train_data.columns[:-1]

X_train = train_data[feature_cols]
y_train = train_data[target_col]
X_test = test_data[feature_cols]
y_test = test_data[target_col]

# Load trained models from individual files
print("\n--- Loading Trained Models ---")
trained_models = {}
model_files = {
    'Logistic Regression': 'model/logistic_regression.pkl',
    'Decision Tree': 'model/decision_tree.pkl',
    'KNN': 'model/knn.pkl',
    'Naive Bayes': 'model/naive_bayes.pkl',
    'Random Forest': 'model/random_forest.pkl',
    'XGBoost': 'model/xgb_model.pkl'
}

for model_name, model_path in model_files.items():
    try:
        with open(model_path, "rb") as f:
            trained_models[model_name] = pickle.load(f)
        print(f"✓ Loaded: {model_name}")
    except FileNotFoundError:
        print(f"✗ Model file not found: {model_path}")
    except Exception as e:
        print(f"✗ Error loading {model_name}: {str(e)}")

# Load target encoder for inverse transform
with open("data/target_encoder.pkl", "rb") as f:
    target_encoder = pickle.load(f)

print("✓ Data and models loaded successfully!")

# ============== DETAILED MODEL EVALUATION ==============
print("\n" + "=" * 80)
print("DETAILED MODEL PERFORMANCE METRICS")
print("=" * 80)

# Create evaluation directory if it doesn't exist
import os
if not os.path.exists("evaluation"):
    os.makedirs("evaluation")

for model_name, model in trained_models.items():
    print(f"\n{model_name.upper()}")
    print("-" * 60)
    
    y_pred = model.predict(X_test)
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=target_encoder.classes_,
                               zero_division=0))
    
    # Save to file
    with open(f"evaluation/{model_name}_report.txt", "w") as f:
        f.write(f"{model_name} - Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(classification_report(y_test, y_pred, 
                                     target_names=target_encoder.classes_,
                                     zero_division=0))

# ============== CONFUSION MATRICES ==============
print("\n" + "=" * 80)
print("GENERATING CONFUSION MATRICES")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, (model_name, model) in enumerate(trained_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=target_encoder.classes_,
                yticklabels=target_encoder.classes_)
    axes[idx].set_title(f'{model_name}', fontweight='bold', fontsize=12)
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig("evaluation/confusion_matrices.png", dpi=300, bbox_inches='tight')
print("✓ Saved: confusion_matrices.png")
plt.close()

# ============== PERFORMANCE COMPARISON ==============
print("\n" + "=" * 80)
print("MODEL PERFORMANCE COMPARISON PLOTS")
print("=" * 80)

# Comparison bar chart
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(results_df.index))
width = 0.15
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']

for i, metric in enumerate(metrics):
    ax.bar(x + i*width, results_df[metric], width, label=metric)

ax.set_xlabel('Models', fontweight='bold')
ax.set_ylabel('Score', fontweight='bold')
ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=14)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(results_df.index, rotation=45, ha='right')
ax.legend()
ax.set_ylim([0, 1.05])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("evaluation/model_comparison.png", dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison.png")
plt.close()

# ============== FEATURE IMPORTANCE ==============
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# Extract feature importance from tree-based models
importance_models = ['Decision Tree', 'Random Forest', 'XGBoost']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, model_name in enumerate(importance_models):
    model = trained_models[model_name]
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]  # Top 10 features
        
        top_features = [feature_cols[i] for i in indices]
        top_importances = importances[indices]
        
        axes[idx].barh(range(len(top_features)), top_importances, color='skyblue', edgecolor='black')
        axes[idx].set_yticks(range(len(top_features)))
        axes[idx].set_yticklabels(top_features)
        axes[idx].set_xlabel('Importance', fontweight='bold')
        axes[idx].set_title(f'{model_name} - Top 10 Features', fontweight='bold')
        axes[idx].invert_yaxis()
        
        # Save feature importance to CSV
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        importance_df.to_csv(f"evaluation/{model_name}_feature_importance.csv", index=False)
        print(f"✓ Saved: {model_name}_feature_importance.csv")

plt.tight_layout()
plt.savefig("evaluation/feature_importance.png", dpi=300, bbox_inches='tight')
print("✓ Saved: feature_importance.png")
plt.close()

# ============== SUMMARY REPORT ==============
print("\n" + "=" * 80)
print("EVALUATION SUMMARY")
print("=" * 80)

summary_stats = results_df.describe().round(4)
print("\n" + summary_stats.to_string())

best_model = results_df['F1-Score'].idxmax()
print(f"\n Best Performing Model: {best_model}")
print(f"   F1-Score: {results_df.loc[best_model, 'F1-Score']:.4f}")
print(f"   Accuracy: {results_df.loc[best_model, 'Accuracy']:.4f}")

print("\n" + "=" * 80)
print("=" * 80)

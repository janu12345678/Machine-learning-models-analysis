import pandas as pd
import numpy as np
import os
import sys
import subprocess
import warnings
warnings.filterwarnings('ignore')

# Create necessary directories
os.makedirs("model", exist_ok=True)

print("=" * 80)
print("MODEL TRAINING - 6 ML MODELS")
print("=" * 80)

# List of model training scripts
model_scripts = [
    'logistic_regression.py',
    'decision_tree.py',
    'knn.py',
    'naive_bayes.py',
    'random_forest.py',
    'xgb_model.py'
]

# Execute each model training script
print("\n--- Executing Individual Model Training Scripts ---\n")

model_results = []
model_dir = os.path.join(os.path.dirname(__file__), 'model')

for script in model_scripts:
    script_path = os.path.join(model_dir, script)
    print(f"\nRunning {script}...")
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=model_dir,
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
        
        # Extract model name and metrics from output
        if "Performance Metrics" in result.stdout:
            lines = result.stdout.split('\n')
            metrics = {}
            for i, line in enumerate(lines):
                if "Accuracy:" in line:
                    metrics['Accuracy'] = float(line.split()[-1])
                elif "Precision:" in line:
                    metrics['Precision'] = float(line.split()[-1])
                elif "Recall:" in line:
                    metrics['Recall'] = float(line.split()[-1])
                elif "F1-Score:" in line:
                    metrics['F1-Score'] = float(line.split()[-1])
                elif "ROC-AUC:" in line:
                    metrics['ROC-AUC'] = float(line.split()[-1])
            
            if metrics:
                model_name = script.replace('.py', '').replace('_', ' ').title()
                metrics['Model'] = model_name
                model_results.append(metrics)
    
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running {script}:")
        print(e.stderr)
    except Exception as e:
        print(f"✗ Unexpected error running {script}: {str(e)}")

# ============== COMPILE RESULTS ==============
print("\n" + "=" * 80)
print("SAVING TRAINED MODELS")
print("=" * 80)

if model_results:
    # Create DataFrame from results
    results_df = pd.DataFrame(model_results)
    results_df = results_df.set_index('Model')
    
    # Ensure correct column order
    column_order = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    results_df = results_df[[col for col in column_order if col in results_df.columns]]
    
    # Save results to CSV (overwrite if exists)
    results_path = os.path.join(model_dir, "model_results.csv")
    results_df.to_csv(results_path)
    print(f"✓ Saved: model/model_results.csv")
    
    # ============== DISPLAY RESULTS ==============
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 80 + "\n")
    print(results_df.to_string())
    
    # Find best model
    if 'F1-Score' in results_df.columns:
        best_model = results_df['F1-Score'].idxmax()
        best_score = results_df.loc[best_model, 'F1-Score']
        print(f"\n🏆 Best Model (by F1-Score): {best_model}")
        print(f"   F1-Score: {best_score:.4f}")
    
    print("\n" + "=" * 80)
else:
    print("✗ No training results to save")

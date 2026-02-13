# ML Models Analysis - Dry Bean Classification

A complete **end-to-end machine learning classification project** using the UCI Dry Bean dataset. This project includes comprehensive data analysis, preprocessing, implementation of 6 ML models, detailed evaluation metrics, and an interactive Streamlit web application.

## 📋 Project Overview

This project demonstrates a full ML pipeline:
1. **Data Loading & Analysis** - EDA with visualizations
2. **Data Preprocessing** - Encoding, scaling, outlier handling
3. **Model Training** - 6 different algorithms
4. **Model Evaluation** - Comprehensive metrics and comparisons
5. **Interactive Dashboard** - Streamlit web app for predictions

## 🎯 Models Implemented

- ✅ **Logistic Regression** - Linear classification baseline
- ✅ **Decision Tree** - Tree-based classifier with interpretability
- ✅ **K-Nearest Neighbors (KNN)** - Distance-based classifier
- ✅ **Naive Bayes** - Probabilistic classifier
- ✅ **Random Forest** - Ensemble method with feature importance
- ✅ **XGBoost** - Gradient boosting for high performance

## 📁 Project Structure

```
ML_models-analysis/
├── app.py                    # Original data fetching script
├── app_streamlit.py          # Interactive Streamlit dashboard
├── analysis.py               # Data exploration & preprocessing
├── train.py                  # Model training (6 models)
├── evaluate.py               # Model evaluation & analysis
├── data/
│   ├── train.csv            # Original dataset
│   ├── train_processed.csv   # Preprocessed training data
│   ├── test_processed.csv    # Preprocessed test data
│   ├── scaler.pkl           # StandardScaler object
│   ├── label_encoders.pkl   # Categorical encoders
│   └── target_encoder.pkl   # Target variable encoder
├── model/
│   ├── trained_models.pkl   # All 6 trained models
│   └── model_results.csv    # Performance metrics
├── visualizations/          # EDA plots
│   ├── 01_class_distribution.png
│   ├── 02_feature_distributions.png
│   └── 03_correlation_matrix.png
├── evaluation/              # Model evaluation results
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── *_report.txt         # Classification reports
└── requirements.txt

```

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn streamlit ucimlrepo
```

Or use the requirements.txt:
```bash
pip install -r requirements.txt
```

### Step 2: Fetch & Load Data
```bash
python app.py
```
This fetches the dry bean dataset from UCI ML repository and saves it to `data/train.csv`.

### Step 3: Data Analysis & Preprocessing
```bash
python analysis.py
```
**Output:**
- Generates EDA visualizations in `/visualizations/`
- Creates preprocessed datasets: `train_processed.csv`, `test_processed.csv`
- Saves scalers and encoders for model serving

### Step 4: Train Models
```bash
python train.py
```
**Output:**
- Trains all 6 models and saves them to `model/trained_models.pkl`
- Generates performance metrics in `model/model_results.csv`
- Displays training progress and model accuracies

### Step 5: Evaluate Models
```bash
python evaluate.py
```
**Output:**
- Generates confusion matrices for all models
- Creates performance comparison charts
- Calculates feature importance for tree-based models
- Produces detailed classification reports in `/evaluation/`

### Step 6: Launch Interactive Dashboard (Streamlit)
```bash
streamlit run app_streamlit.py
```
This launches a web app where you can:
- View model comparisons
- Explore detailed metrics for each model
- Make predictions with custom inputs
- Visualize feature importance

## 📊 Key Features

### Data Analysis
- ✅ Missing value detection
- ✅ Outlier identification (IQR method)
- ✅ Statistical summaries
- ✅ Feature correlation analysis
- ✅ Class distribution analysis

### Preprocessing
- ✅ Categorical encoding (LabelEncoder)
- ✅ Feature scaling (StandardScaler)
- ✅ Train-test split with stratification (80-20)
- ✅ Data persistence for reproducibility

### Model Training
- ✅ 6 different classification algorithms
- ✅ Hyperparameter tuning ready
- ✅ Model serialization for production
- ✅ Training progress monitoring

### Model Evaluation
- ✅ Accuracy, Precision, Recall, F1-Score
- ✅ ROC-AUC score
- ✅ Confusion matrices
- ✅ Classification reports
- ✅ Feature importance analysis
- ✅ Comparative visualizations

### Interactive Dashboard
- ✅ Multi-page Streamlit app
- ✅ Model comparison page
- ✅ Detailed metrics for each model
- ✅ Interactive prediction tool
- ✅ Responsive visualizations

## 📈 Performance Metrics

The project evaluates models using:
- **Accuracy**: Overall correctness of predictions
- **Precision**: Accuracy of positive predictions
- **Recall**: Ability to identify positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve

## 🎨 Visualizations Generated

1. **Class Distribution** - Bar chart of target variable
2. **Feature Distributions** - Histograms for each feature
3. **Correlation Matrix** - Heatmap of feature correlations
4. **Confusion Matrices** - For all 6 models
5. **Model Comparison** - Side-by-side performance chart
6. **Feature Importance** - From Decision Tree, Random Forest, XGBoost

## 💾 Data Files Generated

| File | Purpose |
|------|---------|
| `train_processed.csv` | Scaled and encoded training data |
| `test_processed.csv` | Scaled and encoded test data |
| `scaler.pkl` | StandardScaler for feature normalization |
| `label_encoders.pkl` | Encoders for categorical features |
| `target_encoder.pkl` | Encoder for target variable |
| `trained_models.pkl` | All 6 trained model objects |
| `model_results.csv` | Performance metrics table |
```

### Adjust Model Hyperparameters
Edit `train.py` to modify model configurations:
```python
'Random Forest': RandomForestClassifier(
    n_estimators=200,  # Increase trees
    max_depth=20,      # Increase depth
    random_state=42
)
```

## 📝 Dataset Information

**Dry Bean Dataset (UCI ML Repository)**
- **Samples**: 13,611 dry bean images
- **Features**: 16 morphological features
- **Classes**: 7 dry bean types (SEKER, BARBUNYA, BOMBAY, CALI, HOROZ, SIRA, SUGAR)
- **Feature Types**: All numerical
- **Missing Values**: None

## ⚙️ Requirements

```
pandas>=1.3.0
numpy>=1.20.0
scikit-learn>=0.24.0
xgboost>=1.5.0
matplotlib>=3.3.0
seaborn>=0.11.0
streamlit>=1.0.0
ucimlrepo>=0.0.3
```

## 📚 Learning Outcomes

By following this project, you'll learn:
- Complete ML pipeline implementation
- Data preprocessing and EDA
- Model comparison and selection
- Cross-validation and evaluation metrics
- Feature importance analysis
- Building interactive web dashboards
- Model serialization and deployment

## 🔗 Dataset Source

- **UCI Machine Learning Repository**
- **Dataset ID**: 602 (Dry Bean)
- **Link**: [Dry Bean Dataset](https://archive.ics.uci.edu/ml/datasets/Dry+Bean+Dataset)


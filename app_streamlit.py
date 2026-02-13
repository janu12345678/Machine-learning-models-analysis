import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="ML Models Analysis",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 20px;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🤖 Machine Learning Models Analysis Dashboard")
st.markdown("---")

# Load data and models
@st.cache_resource
def load_data_and_models():
    try:
        # Load test data
        test_data = pd.read_csv("data/test_processed.csv")
        results_df = pd.read_csv("model/model_results.csv", index_col=0)
        
        # Load individual models
        trained_models = {}
        model_files = {
            'Logistic Regression': 'model/logistic_regression.pkl',
            'Decision Tree': 'model/decision_tree.pkl',
            'Knn': 'model/knn.pkl',
            'Naive Bayes': 'model/naive_bayes.pkl',
            'Random Forest': 'model/random_forest.pkl',
            'Xgb Model': 'model/xgb_model.pkl'
        }
        
        for model_name, model_path in model_files.items():
            try:
                with open(model_path, "rb") as f:
                    trained_models[model_name] = pickle.load(f)
            except FileNotFoundError:
                st.warning(f"Model file not found: {model_path}")
        
        # Load target encoder
        with open("data/target_encoder.pkl", "rb") as f:
            target_encoder = pickle.load(f)
        
        return test_data, results_df, trained_models, target_encoder
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None

test_data, results_df, trained_models, target_encoder = load_data_and_models()

if test_data is None:
    st.warning("⚠️ Please run analysis.py and train.py first to generate required files.")
    st.stop()

# Extract X and y
target_col = test_data.columns[-1]
feature_cols = test_data.columns[:-1]
X_test = test_data[feature_cols]
y_test = test_data[target_col]

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page:", 
    ["📊 Dashboard", "📈 Model Comparison", "🔍 Model Details", "🎯 Predictions"])

# ============== PAGE 1: DASHBOARD ==============
if page == "📊 Dashboard":
    st.header("Dashboard Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Models", len(trained_models))
    with col2:
        st.metric("Test Samples", len(y_test))
    with col3:
        st.metric("Number of Features", len(feature_cols))
    
    st.markdown("---")
    
    # Dataset info
    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Class Distribution (Test Set)**")
        class_dist = y_test.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        class_dist.plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
        ax.set_title('Class Distribution', fontweight='bold')
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.write("**Feature Statistics**")
        st.dataframe(X_test.describe().T, use_container_width=True)

# ============== PAGE 2: MODEL COMPARISON ==============
elif page == "📈 Model Comparison":
    st.header("Model Performance Comparison")
    
    # Display results table
    st.subheader("Detailed Performance Metrics")
    st.dataframe(results_df.round(4), use_container_width=True)
    
    # Performance comparison chart
    st.subheader("Performance Visualization")
    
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
    st.pyplot(fig)
    
    # Best model
    best_model = results_df['F1-Score'].idxmax()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Best Model (F1-Score)", best_model, 
                 f"{results_df.loc[best_model, 'F1-Score']:.4f}")
    with col2:
        st.metric("Highest Accuracy", results_df['Accuracy'].idxmax(),
                 f"{results_df['Accuracy'].max():.4f}")
    with col3:
        st.metric("Highest Precision", results_df['Precision'].idxmax(),
                 f"{results_df['Precision'].max():.4f}")

# ============== PAGE 3: MODEL DETAILS ==============
elif page == "🔍 Model Details":
    st.header("Detailed Model Analysis")
    
    selected_model = st.selectbox("Select Model:", list(trained_models.keys()))
    
    if selected_model:
        model = trained_models[selected_model]
        y_pred = model.predict(X_test)
        
        st.subheader(f"{selected_model} Performance")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{results_df.loc[selected_model, 'Accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{results_df.loc[selected_model, 'Precision']:.4f}")
        with col3:
            st.metric("Recall", f"{results_df.loc[selected_model, 'Recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{results_df.loc[selected_model, 'F1-Score']:.4f}")
        
        st.markdown("---")
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=target_encoder.classes_,
                   yticklabels=target_encoder.classes_)
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_xlabel('Predicted Label', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        
        # Classification Report
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred,
                                      target_names=target_encoder.classes_,
                                      output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True)

# ============== PAGE 4: PREDICTIONS ==============
elif page == "🎯 Predictions":
    st.header("Make Predictions")
    
    selected_model = st.selectbox("Select Model for Prediction:", list(trained_models.keys()))
    
    st.subheader("Input Feature Values")
    
    input_data = {}
    cols = st.columns(3)
    
    for idx, feature in enumerate(feature_cols):
        col_idx = idx % 3
        with cols[col_idx]:
            min_val = float(X_test[feature].min())
            max_val = float(X_test[feature].max())
            input_data[feature] = st.slider(
                f"{feature}",
                min_value=min_val,
                max_value=max_val,
                value=(min_val + max_val) / 2,
                step=(max_val - min_val) / 100
            )
    
    # Make prediction
    if st.button("🔮 Make Prediction", key="predict_btn"):
        input_df = pd.DataFrame([input_data])
        model = trained_models[selected_model]
        
        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        
        st.markdown("---")
        st.subheader("Prediction Result")
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**Predicted Class:** {target_encoder.classes_[int(prediction)]}")
        with col2:
            st.info(f"**Confidence:** {prediction_proba.max() * 100:.2f}%")
        
        # Prediction probabilities
        st.subheader("Prediction Probabilities")
        prob_df = pd.DataFrame({
            'Class': target_encoder.classes_,
            'Probability': prediction_proba
        }).sort_values('Probability', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(prob_df['Class'], prob_df['Probability'], color='skyblue', edgecolor='black')
        ax.set_xlabel('Probability', fontweight='bold')
        ax.set_title('Prediction Probabilities', fontweight='bold', fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🤖 ML Models Analysis Dashboard | Built with Streamlit</p>
    <p>Dry Bean Dataset - UCI Machine Learning Repository</p>
</div>
""", unsafe_allow_html=True)

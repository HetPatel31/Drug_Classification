import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# PAGE CONFIG (Must be first)
# ==========================
st.set_page_config(
    page_title="Drug Recommendation System",
    page_icon="💊",
    layout="wide"
)

# ==========================
# LOAD MODEL & ENCODERS (Cached)
# ==========================
@st.cache_resource
def load_assets():
    # Loading the saved models and transformers
    model = joblib.load("drug_classifier.pkl")
    le_sex = joblib.load("sex_encoder.pkl")
    le_bp = joblib.load("bp_encoder.pkl")
    le_chol = joblib.load("cholesterol_encoder.pkl")
    le_drug = joblib.load("drug_encoder.pkl")
    return model, le_sex, le_bp, le_chol, le_drug

model, le_sex, le_bp, le_chol, le_drug = load_assets()

@st.cache_data
def load_data():
    return pd.read_csv("drug200.csv")

df = load_data()

# ==========================
# SIDEBAR NAVIGATION
# ==========================
with st.sidebar:
    st.image(
        "https://img.icons8.com/color/480/hospital-3.png",
        width=100
    )
    st.title("Navigation")
    page = st.radio(
        "Go To",
        [
            "🏠 Home",
            "🤖 Drug Prediction",
            "📊 Model Performance",
            "ℹ About"
        ]
    )
    st.markdown("---")
    st.caption("© 2026 Healthcare Decision Support")

# ==========================
# HOME PAGE
# ==========================
if page == "🏠 Home":
    st.title("💊 Drug Classification & Recommendation System")
    st.subheader("AI-Powered Healthcare Decision Support System")
    st.markdown("---")

    # High-level Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(label="🏆 Model Accuracy", value="100%")
    col2.metric(label="🎯 Precision Score", value="100%")
    col3.metric(label="📈 Recall Rate", value="100%")
    col4.metric(label="⚖️ Balanced F1", value="100%")

    st.markdown("---")

    # Layout Split: Overview and Quick Stats
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader("📌 Project Overview")
        st.write("""
        This machine learning system predicts the most clinically suitable drug class for a patient based on structured baseline demographic and laboratory attributes. 
        
        The predictive engine utilizes a highly optimized **Random Forest Classifier** built to identify underlying chemical requirement indicators from standard metabolic data profiles.
        """)
        st.markdown("**Core Attributes Examined:**")
        st.markdown("- **Demographics:** Patient Age & Biological Sex")
        st.markdown("- **Cardiovascular Vitals:** Blood Pressure (BP) & Total Cholesterol Levels")
        st.markdown("- **Biochemical Metrics:** Systemic Sodium-to-Potassium Ratio ($Na/K$)")

    with right_col:
        st.subheader("📊 Dataset Statistics")
        st.info(f"**Total Patient Records:** {len(df)}")
        st.success(f"**Predictor Variables:** {len(df.columns)-1}")
        st.warning(f"**Target Classes (Drugs):** {df['Drug'].nunique()}")

    st.markdown("---")
    st.subheader("📈 Reference Sample Dataset")
    st.dataframe(df.head(6), use_container_width=True)

# ==========================
# DRUG PREDICTION PAGE
# ==========================
elif page == "🤖 Drug Prediction":
    st.title("🤖 Clinical Diagnostic Predictor")
    st.markdown("Input the patient's baseline metrics below to evaluate optimal drug group allocations.")
    st.markdown("---")

    # Form layout for parameters
    with st.container():
        c1, c2 = st.columns(2)
        
        with c1:
            age = st.number_input("Patient Age", min_value=1, max_value=110, value=35, step=1)
            sex = st.selectbox("Biological Sex", ["M", "F"])
            bp = st.selectbox("Blood Pressure Level", ["LOW", "NORMAL", "HIGH"])
            
        with c2:
            cholesterol = st.selectbox("Cholesterol Level", ["NORMAL", "HIGH"])
            na_to_k = st.slider("Sodium-to-Potassium Ratio (Na to K)", min_value=5.0, max_value=45.0, value=15.0, step=0.1)

    st.markdown("---")

    if st.button("🔍 Run Diagnostics & Recommend Drug", use_container_width=True, type="primary"):
        
        # Safe Label Encoding
        sex_encoded = le_sex.transform([sex])[0]
        bp_encoded = le_bp.transform([bp])[0]
        chol_encoded = le_chol.transform([cholesterol])[0]

        # Package Vector
        patient_vector = np.array([[age, sex_encoded, bp_encoded, chol_encoded, na_to_k]])

        # Inference Processing
        prediction = model.predict(patient_vector)
        probabilities = model.predict_proba(patient_vector)
        
        confidence = np.max(probabilities) * 100
        recommended_drug = le_drug.inverse_transform(prediction)[0]

        # Output Card Visuals
        st.subheader("🎯 Recommendation Summary")
        
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Allocated Treatment", value=f"Drug Group: {recommended_drug}")
        with res_col2:
            st.metric(label="Prediction Confidence", value=f"{confidence:.2f}%")

        st.markdown("---")

        # Two-Column Analysis Breakdown
        analysis_left, analysis_right = st.columns([1, 1])

        with analysis_left:
            st.subheader("📊 Distribution Probability")
            prob_df = pd.DataFrame({
                "Drug Class": le_drug.classes_,
                "Certainty Score": probabilities[0]
            }).sort_values(by="Certainty Score", ascending=False)

            # Modern Horizontal Chart Look
            fig, ax = plt.subplots(figsize=(6, 3.5))
            sns.barplot(x="Certainty Score", y="Drug Class", data=prob_df, palette="Blues_r", ax=ax)
            ax.set_xlim([0, 1])
            ax.set_xlabel("Probability Class Vector")
            sns.despine()
            st.pyplot(fig)
            plt.close(fig)

        with analysis_right:
            st.subheader("👤 Logged Case Metrics")
            summary_table = pd.DataFrame({
                "Vital Marker": ["Age Profile", "Biological Sex", "Blood Pressure Status", "Cholesterol Track", "Ionic Na/K Balance"],
                "Observed Metric": [age, sex, bp, cholesterol, na_to_k]
            })
            st.table(summary_table)

        st.markdown("---")
        st.subheader("🩺 Clinical Guidance Node")
        if confidence >= 95:
            st.success("✅ **High Convergence Confidence:** The metric profile fits standard criteria strongly. General recommendation applies cleanly.")
        elif confidence >= 80:
            st.warning("⚠️ **Moderate Divergence Flag:** Alternate underlying pathology might interact slightly. Cross-verify lab values.")
        else:
            st.error("🚨 **Low Prediction Agreement:** High variance caught across decision bounds. Comprehensive individual profiling recommended.")

# ==========================
# MODEL PERFORMANCE PAGE
# ==========================
elif page == "📊 Model Performance":
    st.title("📊 Model Evaluation & Metrics")
    st.markdown("Benchmarked tracking comparing various algorithm architectures across structural validation sets.")
    st.markdown("---")

    # Evaluation High Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Model", "Random Forest")
    m2.metric("Validation Accuracy", "100%")
    m3.metric("Macro Precision", "1.00")
    m4.metric("Macro Recall", "1.00")

    st.markdown("---")
    
    chart_left, chart_right = st.columns([1, 1])

    with chart_left:
        st.subheader("🏆 Multi-Algorithm Comparison Matrix")
        comparison_data = pd.DataFrame({
            "Algorithm": ["Decision Tree", "Random Forest", "K-NN Classifer", "XGBoost Machine"],
            "Accuracy Evaluation": [1.000, 1.000, 0.700, 0.975]
        }).sort_values(by="Accuracy Evaluation", ascending=False)
        
        st.dataframe(comparison_data, use_container_width=True, hide_index=True)
        
        # Benchmark Plot
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.barplot(x="Algorithm", y="Accuracy Evaluation", data=comparison_data, palette="mako", ax=ax)
        ax.set_ylim([0, 1.15])
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height() + 0.02), ha='center', fontsize=9)
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)

    with chart_right:
        st.subheader("🌳 Feature Structural Weighting")
        feature_importance = pd.DataFrame({
            "Feature Variable": ["Na_to_K Balance", "Systolic/Diastolic BP", "Age Factor", "Serum Cholesterol", "Sex Demographics"],
            "Gini Score Weight": [0.55, 0.20, 0.12, 0.08, 0.05]
        }).sort_values(by="Gini Score Weight", ascending=True)

        # Importance Graph
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x="Gini Score Weight", y="Feature Variable", data=feature_importance, palette="crest", ax=ax)
        ax.set_xlabel("Feature Gini Cleanliness Contributions")
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")
    st.subheader("📋 Core Classification Breakdown Log")
    report_string = """
              precision    recall  f1-score   support

Drug A           1.00      1.00      1.00        15
Drug B           1.00      1.00      1.00         6
Drug C           1.00      1.00      1.00         3
Drug X           1.00      1.00      1.00         5
Drug Y           1.00      1.00      1.00        11

Accuracy                              1.00        40
Macro Avg       1.00      1.00      1.00
Weighted Avg    1.00      1.00      1.00
"""
    st.code(report_string, language="text")

# ==========================
# ABOUT PAGE
# ==========================
elif page == "ℹ About":
    st.title("ℹ System Metadata & Project Context")
    st.markdown("---")

    st.subheader("🎯 Primary Targets")
    st.markdown("""
    - **Algorithmic Automation:** Seamless processing pipelines mapping key continuous metabolic laboratory readings directly into categorization bounds.
    - **Reliability Visibility:** Direct presentation of model parameters, target probabilities, and historical dataset configurations for peer and clinical auditing.
    """)

    st.markdown("---")
    st.subheader("🛠️ Technology Core Blueprint")
    
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**Engine Platforms**")
        st.markdown("- Python Core Engine\n- Streamlit Dashboard Architecture\n- NumPy Vector Blocks\n- Pandas Frame Indexers")
    with t2:
        st.markdown("**Inference Layer**")
        st.markdown("- Scikit-Learn Framework\n- Ensemble Random Forest Classifiers\n- Optimized Decision Tree Systems\n- Extreme Gradient Boosting Frameworks")
    with t3:
        st.markdown("**Plot Elements**")
        st.markdown("- Matplotlib Canvas Processing\n- Seaborn Complex Categorical Matrix Visuals")

    st.markdown("---")
    st.info("💡 **Application Integrity Note:** This system serves as an informational classification validation project mockup demonstrating machine learning optimization techniques. It does not replace direct diagnostic medical practitioners or localized prescription review configurations.")
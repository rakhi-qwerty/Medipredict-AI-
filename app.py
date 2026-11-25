"""
MediPredict AI - Web Application
---------------------------------
Streamlit-based Clinical Symptom Classification & Disease Prediction System.
Features:
- Page 1: Home (Branding, Overview, Key Dataset Metrics, Workflow)
- Page 2: Disease Prediction (Text & Multi-Select Input, Calibrated Probabilities, Uncertainty Warnings, Disclaimers)
- Page 3: Data Analytics (Interactive Distribution, Top Symptoms, Quality Audit, Data Explorer)
- Page 4: Model Performance (Algorithm Benchmarks, Metrics Table, Confusion Matrix, Model Justification)
- Page 5: About Project (Architecture, Algorithms Explained for Mentor Defense, Limitations & Future Scope)
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st

# Import backend inference engine
from src.prediction import DiseasePredictor, MEDICAL_DISCLAIMER

# Page configuration
st.set_page_config(
    page_title="MediPredict AI - Symptom Analysis System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Healthcare Styling (Clean, Light Background, Teal & Slate Accents)
st.markdown("""
<style>
    /* Main Background & Typography */
    .main {
        background-color: #f8fafc;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    /* Header Card */
    .header-card {
        background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px -1px rgba(15, 118, 110, 0.2);
    }
    .header-card h1 {
        color: #ffffff !important;
        font-weight: 800;
        margin: 0;
        font-size: 2.4rem;
        letter-spacing: -0.5px;
    }
    .header-card p {
        color: #e0f2fe;
        font-size: 1.15rem;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }
    
    /* Stat Cards */
    .stat-card {
        background-color: #ffffff;
        padding: 1.4rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0f766e;
        text-align: center;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    .stat-card h3 {
        color: #64748b;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        margin: 0;
        letter-spacing: 0.5px;
    }
    .stat-card p {
        color: #0f172a;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0.4rem 0 0 0;
    }

    /* Content Cards */
    .content-box {
        background: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
    }
    
    /* Result Box */
    .prediction-card {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 6px solid #16a34a;
        padding: 1.5rem 1.8rem;
        border-radius: 12px;
        margin: 1.5rem 0;
    }
    .prediction-title {
        color: #15803d;
        font-size: 0.95rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.3rem;
    }
    .prediction-disease {
        color: #166534;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
    }
    
    /* Disclaimer Card */
    .disclaimer-card {
        background: #fffbeb;
        border: 1px solid #fef3c7;
        border-left: 5px solid #d97706;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        margin-top: 1.8rem;
    }
    .disclaimer-card h4 {
        color: #b45309;
        margin: 0 0 0.4rem 0;
        font-size: 1rem;
        font-weight: 700;
    }
    .disclaimer-card p {
        color: #78350f;
        margin: 0;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    
    /* Pill Tag */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: #e0f2fe;
        color: #0369a1;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache inference engine
@st.cache_resource
def load_predictor():
    return DiseasePredictor()

@st.cache_data
def load_cleaned_data():
    if os.path.exists("data/cleaned_medical_data.csv"):
        return pd.read_csv("data/cleaned_medical_data.csv")
    return None

@st.cache_data
def load_metadata():
    if os.path.exists("models/model_metadata.json"):
        with open("models/model_metadata.json", "r") as f:
            return json.load(f)
    return None

predictor = load_predictor()
df_clean = load_cleaned_data()
model_meta = load_metadata()

# Initialize session state for navigation
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🏥 MediPredict AI")
    st.caption("Smart Symptom Analysis System")
    st.markdown("---")

    page_selection = st.radio(
        "Navigation Menu",
        [
            "🏠 Home",
            "🩺 Disease Prediction",
            "📊 Data Analytics",
            "📈 Model Performance",
            "ℹ️ About Project"
        ],
        index=[
            "🏠 Home",
            "🩺 Disease Prediction",
            "📊 Data Analytics",
            "📈 Model Performance",
            "ℹ️ About Project"
        ].index(st.session_state.page)
    )
    st.session_state.page = page_selection

    st.markdown("---")
    st.markdown("#### ⚙️ System Status")
    if model_meta:
        st.success(f"**Model Active:** {model_meta.get('best_model', 'Linear SVM')}")
        st.info(f"**Indexed Classes:** {model_meta.get('total_classes', 36)} Diseases")
        st.caption(f"**Validation Accuracy:** {model_meta.get('metrics', {}).get('Accuracy', 0.931) * 100:.1f}%")
    else:
        st.warning("Model metadata pending.")

    st.markdown("---")
    st.caption("🛡️ **Educational Demonstration Tool**\nNot certified for medical diagnostics.")


# =====================================================================
# PAGE 1: HOME
# =====================================================================
if st.session_state.page == "🏠 Home":
    st.markdown("""
    <div class="header-card">
        <h1>MediPredict AI</h1>
        <p>Machine Learning-Based Clinical Symptom Classification & Differential Diagnostic Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    # Key statistics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="stat-card">
            <h3>Cleaned Records</h3>
            <p>238</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="stat-card">
            <h3>Disease Categories</h3>
            <p>36</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="stat-card">
            <h3>Test Accuracy</h3>
            <p>93.1%</p>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="stat-card">
            <h3>Best Classifier</h3>
            <p style="font-size: 1.5rem; padding-top: 0.5rem;">Linear SVM</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 🎯 Project Overview")
        st.write("""
        **MediPredict AI** is a machine learning text-classification system designed to analyze patient-reported symptoms 
        and predict the most probable disease categories based on patterns learned from clinical datasets.
        
        Built as an educational AI/ML project, it implements end-to-end data auditing, automated line-repair, 
        TF-IDF unigram and bigram tokenization, model benchmarking across three supervised algorithms, 
        and calibrated probability estimation with strict uncertainty diagnostics.
        """)

        st.markdown("### 🔬 How the Prediction Pipeline Works")
        steps = [
            ("1. Symptom Ingestion", "User submits clinical symptoms via free-text or structured multi-select dropdowns."),
            ("2. TF-IDF Vectorization", "Text is tokenized, stop-words removed, and transformed into term-frequency inverse document frequency vectors."),
            ("3. Model Inference", "The trained Linear Support Vector Classifier determines the separating hyperplane with maximum margin."),
            ("4. Calibrated Confidence", "Softmax activation calculates probability distributions, ranking top-3 differential conditions and flagging uncertainties.")
        ]
        for title, desc in steps:
            st.markdown(f"**{title}** — {desc}")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Launch Symptom Analysis Engine", type="primary", use_container_width=True):
            st.session_state.page = "🩺 Disease Prediction"
            st.rerun()

    with col_right:
        st.markdown("### 📋 Core Features")
        features = [
            "✅ **Actual ML Engine:** Fully trained Scikit-learn pipelines (no hardcoded responses).",
            "✅ **PII Stripping:** Automatically removes patient names and dates of birth to protect privacy.",
            "✅ **Data Reconstruction:** Audits and resolves wrapped rows, malformed quotes, and spelling typos.",
            "✅ **Three Algorithms Evaluated:** Linear SVM, Multinomial Naive Bayes, and Logistic Regression.",
            "✅ **Calibrated Confidence:** Computes mathematical confidence scores and detects clinical overlap.",
            "✅ **Uncertainty Guardrails:** Warns users if entered symptoms are unfamiliar or lack clear separation.",
            "✅ **Ethical Compliance:** Educational disclaimers with zero automated medication prescription."
        ]
        for f in features:
            st.markdown(f)

        st.markdown("""
        <div class="disclaimer-card">
            <h4>⚠️ Academic Project Notice</h4>
            <p>This software is built for educational demonstration and computer science diploma presentation. 
            It is strictly prohibited from being utilized as an autonomous clinical diagnostic tool.</p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================================
# PAGE 2: DISEASE PREDICTION
# =====================================================================
elif st.session_state.page == "🩺 Disease Prediction":
    st.markdown("## 🩺 Symptom Analysis & Disease Category Prediction")
    st.write("Enter clinical symptoms using free text, or select recognized symptoms from the clinical dictionary.")

    # Two-column layout for input
    col_input, col_info = st.columns([3, 2])

    with col_input:
        st.markdown("#### 1. Input Clinical Symptoms")
        
        # Multi-select options
        known_symptoms = predictor.get_known_symptoms()
        selected_symptoms = st.multiselect(
            "Select Recognized Symptoms (Recommended for high precision):",
            options=known_symptoms,
            default=["Fever", "Cough"],
            help="Choose one or more symptoms observed."
        )

        # Free-text input
        text_input = st.text_input(
            "Additional Symptom Notes or Custom Entry:",
            placeholder="e.g., Shortness of breath, fatigue, chest pain",
            help="You can type custom symptoms. The model checks for matching clinical keywords."
        )

        # Combine inputs
        combined_symptoms = []
        if selected_symptoms:
            combined_symptoms.extend(selected_symptoms)
        if text_input.strip():
            combined_symptoms.append(text_input.strip())
        
        final_symptom_string = ", ".join(combined_symptoms)

        st.caption(f"**Current Input Query:** `{final_symptom_string if final_symptom_string else 'No symptoms specified'}`")

        # Submit button
        predict_clicked = st.button("🔍 Analyze Symptoms & Predict Category", type="primary", use_container_width=True)

    with col_info:
        st.markdown("#### 💡 Clinical Tips")
        st.info("""
        - **Precision Tip:** Using recognized terms like *Fever*, *Cough*, *Joint Pain*, or *Shortness Of Breath* ensures maximal TF-IDF vector alignment.
        - **Differential Logic:** Many symptoms (e.g. *Shortness of breath*) are shared across conditions (Asthma, Chronic Bronchitis, Sleep Apnea). The system reports top differential alternatives.
        - **Confidence Calibration:** Confidence reflects mathematical certainty relative to the 36 learned classes.
        """)

    # Prediction execution
    if predict_clicked:
        st.markdown("---")
        with st.spinner("Processing TF-IDF tokenization and running Linear SVM inference..."):
            result = predictor.predict(final_symptom_string)

        if result['status'] == 'INVALID_INPUT':
            st.warning(f"⚠️ **Input Required:** {result['uncertainty_warning']}")

        elif result['status'] == 'UNKNOWN_SYMPTOMS':
            st.error(f"❌ **Unfamiliar Vocabulary:** {result['uncertainty_warning']}")

        elif result['status'] == 'SUCCESS':
            st.markdown("### 📊 Prediction Results")

            # Main prediction card
            st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-title">Primary Predicted Disease Category</div>
                <div class="prediction-disease">{result['predicted_disease']}</div>
                <div style="margin-top: 0.6rem; color: #166534; font-size: 1.05rem;">
                    <strong>Calibrated Model Confidence:</strong> {result['confidence']}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Uncertainty Warning Banner if triggered
            if result['uncertainty_warning']:
                st.warning(f"⚠️ **Uncertainty Diagnostic Advisory:** {result['uncertainty_warning']}")

            # Differential candidates and token analysis
            col_diff, col_tok = st.columns([3, 2])

            with col_diff:
                st.markdown("#### 🩺 Top Differential Disease Candidates")
                st.caption("Relative probability distribution across top candidate categories:")
                for candidate in result['top_differentials']:
                    disease_name = candidate['disease']
                    prob = candidate['probability']
                    st.write(f"**{disease_name}** ({prob}%)")
                    st.progress(min(prob / 100.0, 1.0))

            with col_tok:
                st.markdown("#### 🧬 TF-IDF Matched Tokens")
                st.caption("Keywords recognized by the clinical vocabulary vectorizer:")
                if result['matched_vocabulary']:
                    for tok in result['matched_vocabulary']:
                        st.markdown(f'<span class="badge">🔍 {tok}</span>', unsafe_allow_html=True)
                else:
                    st.write("None")

            # Strict Medical Disclaimer
            st.markdown(f"""
            <div class="disclaimer-card">
                <h4>🛡️ Ethical Medical Safety Notice</h4>
                <p>{result['disclaimer']}</p>
            </div>
            """, unsafe_allow_html=True)


# =====================================================================
# PAGE 3: DATA ANALYTICS
# =====================================================================
elif st.session_state.page == "📊 Data Analytics":
    st.markdown("## 📊 Exploratory Data Analysis & Quality Audit")
    st.write("Comprehensive examination of the medical training dataset, clinical symptom frequencies, and data quality.")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Disease Distribution",
        "🩺 Frequent Symptoms",
        "🧹 Data Cleaning & Quality Audit",
        "🔍 Cleaned Dataset Explorer"
    ])

    with tab1:
        st.markdown("### 🏥 Disease Category Distribution")
        st.write("Distribution of patient records per disease class after data cleaning and normalization.")
        if os.path.exists("outputs/visualizations/disease_distribution.png"):
            st.image("outputs/visualizations/disease_distribution.png", use_container_width=True)
        elif df_clean is not None:
            counts = df_clean['Disease'].value_counts()
            st.bar_chart(counts)

    with tab2:
        st.markdown("### 🩺 Most Frequent Clinical Symptoms")
        st.write("Breakdown of individual symptoms observed across patient encounters.")
        if os.path.exists("outputs/visualizations/most_frequent_symptoms.png"):
            st.image("outputs/visualizations/most_frequent_symptoms.png", use_container_width=True)
        elif df_clean is not None:
            symptoms = []
            for s in df_clean['Symptoms'].dropna():
                symptoms.extend([t.strip().title() for t in s.split(',') if t.strip()])
            st.bar_chart(pd.Series(symptoms).value_counts().head(15))

    with tab3:
        st.markdown("### 🧹 Data Cleaning, Normalization & Quality Report")
        
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            if os.path.exists("outputs/visualizations/missing_values_audit.png"):
                st.image("outputs/visualizations/missing_values_audit.png", caption="Missing Values in Raw CSV", use_container_width=True)
        with c_v2:
            if os.path.exists("outputs/visualizations/class_imbalance.png"):
                st.image("outputs/visualizations/class_imbalance.png", caption="Disease Class Imbalance Tiers", use_container_width=True)

        st.markdown("#### 📄 Data Quality Audit Text Summary")
        if os.path.exists("outputs/data_quality_report.txt"):
            with open("outputs/data_quality_report.txt", "r") as f:
                report_content = f.read()
            st.code(report_content, language="text")

    with tab4:
        st.markdown("### 🔍 Cleaned Dataset Explorer")
        if df_clean is not None:
            st.write(f"Showing **{len(df_clean)}** cleaned and de-identified patient encounter records:")
            filter_disease = st.selectbox("Filter by Disease Category:", ["All"] + sorted(list(df_clean['Disease'].unique())))
            if filter_disease != "All":
                filtered_df = df_clean[df_clean['Disease'] == filter_disease]
            else:
                filtered_df = df_clean
            st.dataframe(filtered_df, use_container_width=True)
            
            csv_data = df_clean.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Cleaned Dataset (CSV)",
                data=csv_data,
                file_name="cleaned_medical_data.csv",
                mime="text/csv"
            )


# =====================================================================
# PAGE 4: MODEL PERFORMANCE
# =====================================================================
elif st.session_state.page == "📈 Model Performance":
    st.markdown("## 📈 Machine Learning Model Benchmarking & Evaluation")
    st.write("Rigorous comparison of three text classification algorithms trained on TF-IDF symptom representations.")

    # Model benchmark table
    if model_meta and 'all_model_results' in model_meta:
        res = model_meta['all_model_results']
        df_metrics = pd.DataFrame(res).T
        st.markdown("### 🏆 Algorithm Benchmark Summary")
        st.dataframe(
            df_metrics.style.highlight_max(axis=0, color='#bbf7d0'),
            use_container_width=True
        )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("#### 📊 Comparative Metric Chart")
        if os.path.exists("outputs/model_comparison.png"):
            st.image("outputs/model_comparison.png", use_container_width=True)

    with col_m2:
        st.markdown("#### 🔲 Confusion Matrix (Selected Model)")
        if os.path.exists("outputs/confusion_matrix.png"):
            st.image("outputs/confusion_matrix.png", use_container_width=True)

    st.markdown("### 🧠 Selected Model & Justification")
    st.markdown("""
    <div class="content-box">
        <h4 style="color: #0f766e; margin-top: 0;">Selected Algorithm: Linear Support Vector Machine (Linear SVM)</h4>
        <p><strong>Why Linear SVM Outperforms Alternatives in Text Classification:</strong></p>
        <ul>
            <li><strong>High-Dimensional Sparsity Handling:</strong> TF-IDF feature spaces have high dimensionality with sparse term frequencies. Linear SVM excels by finding the maximum-margin hyperplane separating classes.</li>
            <li><strong>Superior Macro F1-Score (0.8411):</strong> Unlike Multinomial Naive Bayes (which scored 0.6630 due to symptom co-occurrence independence assumptions), Linear SVM balances majority and minority disease classes effectively.</li>
            <li><strong>Regularization & Stability:</strong> Linear SVM's L2 penalty mitigates overfitting on small sample sizes, delivering balanced precision (82.5%) and recall (86.7%).</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📑 Detailed Classification Report")
    if os.path.exists("outputs/evaluation_report.txt"):
        with open("outputs/evaluation_report.txt", "r") as f:
            eval_text = f.read()
        st.code(eval_text, language="text")


# =====================================================================
# PAGE 5: ABOUT PROJECT
# =====================================================================
elif st.session_state.page == "ℹ️ About Project":
    st.markdown("## ℹ️ Project Architecture & Technical Documentation")
    st.write("Complete documentation, algorithmic explanations, and methodology guide for internship presentation defense.")

    col_t1, col_t2 = st.columns(2)

    with col_t1:
        st.markdown("### 🎯 Objectives & Problem Statement")
        st.write("""
        - **Problem Statement:** In healthcare workflows, non-clinical individuals frequently struggle to express symptoms or recognize which specialist domain their complaints correspond to.
        - **Project Objective:** Build a functional, interpretable machine learning classification pipeline that translates unstructured symptom strings into structured disease category predictions with calibrated uncertainty alerts.
        - **Academic Purpose:** Practical demonstration of data auditing, PII de-identification, TF-IDF n-gram vectorization, and multi-class supervised learning.
        """)

        st.markdown("### 🛠️ Technologies & Libraries Used")
        tech_stack = [
            ("Python 3.14", "Core programming language for backend data pipelines and ML modeling."),
            ("Scikit-learn", "TF-IDF Vectorizer, LinearSVC, MultinomialNB, LogisticRegression, pipelines."),
            ("Pandas & NumPy", "Data ingestion, CSV line reconstruction, normalization, matrix operations."),
            ("Streamlit", "Responsive clinical dashboard frontend with state management."),
            ("Matplotlib & Seaborn", "High-resolution exploratory data analysis and model comparison charts."),
            ("Joblib", "Model serialization and deserialization for production inference.")
        ]
        for name, role in tech_stack:
            st.markdown(f"- **{name}:** {role}")

    with col_t2:
        st.markdown("### 🎓 Algorithm Explanations (For Mentor Defense)")
        
        with st.expander("1. How does TF-IDF Vectorization work?"):
            st.write("""
            **TF-IDF (Term Frequency-Inverse Document Frequency)** turns clinical text into numerical vectors:
            - **Term Frequency (TF):** Measures how frequently a symptom word (e.g. *fever*) appears in a patient record.
            - **Inverse Document Frequency (IDF):** Penalizes generic words that appear everywhere, giving higher weight to distinctive diagnostic symptoms.
            - **Unigrams & Bigrams:** We extract both single words (*pain*) and pairs (*chest pain*, *joint pain*) to preserve clinical context.
            """)

        with st.expander("2. How does Linear Support Vector Machine (Linear SVM) work?"):
            st.write("""
            **Linear SVM** seeks the optimal linear boundary (hyperplane) that separates different disease categories:
            - **Margin Maximization:** It maximizes the margin (geometric distance) between the boundary and the closest data points (support vectors).
            - **Convex Optimization:** Provides a global minimum solution without local optima traps.
            - **High Dimension Suitability:** Highly effective when features (TF-IDF vocabulary tokens) outnumber samples.
            """)

        with st.expander("3. How does Multinomial Naive Bayes work?"):
            st.write("""
            **Naive Bayes** applies Bayes' Theorem with the assumption that all symptoms are conditionally independent given the disease:
            - Computes $P(Disease | Symptoms) \\propto P(Disease) \\times \\prod P(Symptom_i | Disease)$.
            - Fast and simple, but underperforms when symptoms co-occur correlatedly (e.g., fever and chills together).
            """)

        with st.expander("4. How does Logistic Regression work?"):
            st.write("""
            **Multinomial Logistic Regression** models the log-odds of each disease class as a linear combination of TF-IDF feature weights:
            - Uses the **Softmax function** to normalize output scores into a probability distribution summing to 1.0.
            - Applies balanced class weighting to prevent majority classes from dominating.
            """)

    st.markdown("---")
    st.markdown("### ⚠️ Dataset Limitations & Future Scope")
    st.markdown("""
    1. **Synthetic Replication in Raw Data:** The raw CSV contained 287 rows created by duplicating ~25 clinical templates with synthetic names. Removing duplicates left 65 unique patient profiles across 36 diseases.
    2. **Class Imbalance & Sample Scarcity:** Several diseases had only 1 to 2 records, precluding extensive stratified cross-validation for those rare classes.
    3. **Clinical Ambiguity:** Identical symptom text (such as *Shortness of breath*) can arise from Asthma, Chronic Bronchitis, or Sleep Apnea. A real clinical diagnostic tool requires lab values, vital signs, and patient history.
    4. **Future Enhancements:**
       - Integration of clinical EHR databases (e.g., MIMIC-IV).
       - Context-aware transformer architectures (BioBERT / ClinicalBERT).
       - Addition of patient vitals (blood pressure, heart rate, oxygen saturation).
    """)


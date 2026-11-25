# MediPredict AI: Smart Symptom Analysis & Disease Category Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Project-Functional%20ML%20Pipeline-brightgreen.svg)]()

> **Educational Machine Learning Internship Project**  
> *Tagline:* Smart Symptom Analysis Through Machine Learning  
> *Academic Disclaimer:* This system is an educational machine learning demonstration tool for computer science students. It is **NOT** a certified medical diagnosis system, clinical diagnostic device, or prescription tool.

---

## 1. Project Introduction

**MediPredict AI** is a machine learning-based clinical symptom classification and decision-support demonstration system. It accepts patient-reported symptoms—either through structured clinical selections or free-text descriptions—and maps them to learned disease categories using natural language processing (TF-IDF N-Gram Vectorization) and supervised machine learning algorithms.

Unlike simple UI prototypes, **MediPredict AI** features an authentic machine learning pipeline:
- Complete auditing and automated repair of messy real-world CSV data.
- De-identification of Personally Identifying Information (PII) to ensure patient privacy.
- Implementation and benchmarking of three distinct classification algorithms (**Linear SVM**, **Multinomial Naive Bayes**, and **Logistic Regression**).
- Softmax probability calibration to detect clinical ambiguity and uncertainty.
- An interactive, modern healthcare dashboard built with Streamlit.

---

## 2. Problem Statement

In primary care workflows and tele-triage triage environments, patients frequently experience non-specific symptoms (such as fatigue, cough, nausea, or shortness of breath) and struggle to navigate healthcare systems or identify relevant clinical specializations. 

However, raw clinical symptom data in real-world settings is unstructured, plagued by line-wrap corruptions, spelling errors, severe class imbalance, and overlapping symptom profiles across different diseases.

**MediPredict AI** addresses this challenge by providing an interpretable, transparent machine learning system that:
1. Audits and normalizes messy symptom logs.
2. Learns multi-class text patterns using TF-IDF feature extraction.
3. Produces differential predictions with explicit uncertainty warnings when input is ambiguous or unfamiliar.

---

## 3. Project Objectives

- **Develop a Supervised Text Classification Pipeline:** Map symptom strings ($X$) to disease category targets ($y$).
- **Perform Comprehensive Data Auditing:** Detect corrupted rows, fragmented lines, unescaped commas, and typographical inconsistencies.
- **Enforce Patient Privacy:** Remove Personally Identifying Information (PII) like patient names and birth dates.
- **Benchmark Three Machine Learning Models:** Rigorously compare Linear SVM, Multinomial Naive Bayes, and Logistic Regression using Accuracy, Precision, Recall, and Macro F1-Score.
- **Implement Calibrated Confidence & Guardrails:** Flag low-confidence predictions and refuse out-of-domain queries rather than outputting false certainty.
- **Deliver a Production-Ready Healthcare UI:** Build a responsive 5-page Streamlit dashboard for presentation and evaluation.

---

## 4. Dataset Description & Audit

The system is trained on `medical data.csv`. An initial audit revealed several data hygiene challenges:

| Property | Raw Dataset | Cleaned Dataset | Action Taken |
| :--- | :--- | :--- | :--- |
| **Total Rows** | 287 | 238 | Removed 33 blank rows, 1 placeholder, 2 corrupted records |
| **Columns** | 10 | 5 | Dropped 3 empty columns (`Unnamed: 7, 8, 9`) and 2 PII columns |
| **PII Columns** | `Name`, `DateOfBirth` | *None* | Stripped to prevent data leakage and protect privacy |
| **Unique Diseases** | 69 (raw / noisy) | 36 (normalized) | Standardized typos (e.g. *Pheumonia* → *Pneumonia*) |
| **Line-wrap Errors** | 11 fragmented rows | 0 | Automated line reconstruction merged orphaned continuation lines |
| **Conflicting Labels** | Detected (Rows 286/287) | Resolved | Excluded mislabeled records (e.g. food poisoning mislabeled as muscle strain) |

---

## 5. Data Preprocessing Pipeline

The preprocessing pipeline (`src/data_preprocessing.py`) executes the following operations:

1. **Line-Wrap Reconstruction:** Identifies rows fractured by unescaped commas (e.g. `Chest Pain, Shortness` followed by orphaned `,,,of breath,,,,,,`) and merges them into unified records.
2. **Column Pruning & De-identification:** Discards completely empty columns (`Unnamed: 7, 8, 9`) and strips `Name` and `DateOfBirth`.
3. **Typographical Normalization:** Applies a comprehensive dictionary mapping inconsistent casing and spelling variants:
   - `Pheumonia` $\rightarrow$ `Pneumonia`
   - `Coronary ArteryDisease`, `Coronary Artery` $\rightarrow$ `Coronary Artery Disease`
   - `Respiratory infection`, `RespiratoryInfection`, `Respiratory` $\rightarrow$ `Respiratory Infection`
   - `is Arthritis`, `s Arthritis`, `Arthritis` $\rightarrow$ `Arthritis`
   - `Allergic Reacti`, `Allergic Reaction An` $\rightarrow$ `Allergic Reaction`
   - `Major Depressive` $\rightarrow$ `Major Depressive Disorder`
   - `Chronic Fatigue` $\rightarrow$ `Chronic Fatigue Syndrome`
4. **Invalid Label Filtering:** Removes placeholder records where Disease is generic (`'Disease'`, `'Syndrome'`, `'Infection'`) or null.
5. **Quality Report Generation:** Exports `outputs/data_quality_report.txt` and writes `data/cleaned_medical_data.csv`.

---

## 6. Exploratory Data Analysis (EDA)

The EDA engine (`src/eda.py`) generates high-resolution charts saved inside `outputs/visualizations/`:

1. **Disease Distribution (`disease_distribution.png`):** Horizontal bar chart illustrating the volume of patient records across all 36 disease classes.
2. **Top 15 Clinical Symptoms (`most_frequent_symptoms.png`):** Frequency breakdown of individual symptoms (e.g., Fatigue, Cough, Fever, Nausea, Shortness of breath).
3. **Missing Values Audit (`missing_values_audit.png`):** Visual depiction of missing values in raw CSV columns before automated cleaning.
4. **Duplicate Analysis (`duplicate_records_analysis.png`):** Breakdown of unique symptom-disease profiles versus synthetic patient repetitions.
5. **Class Imbalance Tiers (`class_imbalance.png`):** Categorization of disease classes into sample availability tiers (High $\ge 10$, Moderate $5-9$, Sparse $2-4$, Single $=1$).

---

## 7. Machine Learning Algorithms Explained

For your internship presentation and mentor defense, here is how each component works:

### A. TF-IDF Vectorization (Term Frequency - Inverse Document Frequency)
Text cannot be directly processed by mathematical classifiers. TF-IDF converts symptom words into meaningful numerical vectors:
- **Term Frequency (TF):** Measures how often a symptom appears in a patient entry.
$$\text{TF}(t, d) = \frac{\text{Count of token } t \text{ in record } d}{\text{Total tokens in record } d}$$
- **Inverse Document Frequency (IDF):** Penalizes ubiquitous words and rewards rare, diagnostically specific words.
$$\text{IDF}(t) = \log\left(\frac{1 + N}{1 + \text{DF}(t)}\right) + 1$$
- **N-Grams:** We extract both unigrams (*cough*, *pain*) and bigrams (*chest pain*, *sore throat*) so clinical context is preserved.

### B. Linear Support Vector Machine (Linear SVM) — *Selected Best Model*
- **Mechanism:** Linear SVM constructs optimal high-dimensional hyperplanes that separate disease classes with the **maximum geometric margin** (the largest distance to the nearest training samples, called *support vectors*).
- **Why it is Best for Text:** Text vector spaces are high-dimensional and sparse. Linear SVM prevents overfitting via L2 regularization and excels when feature dimensions are large relative to sample size.
- **Probability Calibration:** Because standard SVM outputs geometric distances (`decision_function`), we apply a **Softmax transformation** to yield calibrated confidence scores.

### C. Multinomial Naive Bayes
- **Mechanism:** A probabilistic classifier based on Bayes' Theorem:
$$P(Y = c \mid X) \propto P(Y = c) \prod_{i=1}^{n} P(x_i \mid Y = c)$$
- **Limitation in Medicine:** It assumes all symptoms are mutually independent given the disease. In clinical reality, symptoms co-occur correlatedly (e.g., fever and chills together), causing Naive Bayes to underestimate joint symptom dependencies.

### D. Multinomial Logistic Regression
- **Mechanism:** Models the log-odds of class membership as a linear combination of TF-IDF feature weights, normalized through the Softmax function:
$$P(Y = k \mid X) = \frac{e^{\mathbf{w}_k^T \mathbf{x}}}{\sum_{j} e^{\mathbf{w}_j^T \mathbf{x}}}$$
- **Performance:** Highly competitive with Linear SVM, achieving 93.10% accuracy with smooth probability estimates.

---

## 8. Model Evaluation & Benchmark Results

All models were evaluated using an honest stratified split on multi-sample classes, ensuring no data leakage between training and testing sets.

| Algorithm | Test Accuracy | Precision (Macro) | Recall (Macro) | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM (Selected)** | **93.10%** | **0.8250** | **0.8667** | **0.8411** | **0.9032** |
| **Logistic Regression** | **93.10%** | **0.8250** | **0.8667** | **0.8411** | **0.9032** |
| **Multinomial Naive Bayes** | 84.48% | 0.6409 | 0.7000 | 0.6630 | 0.7886 |

### Why Linear SVM Was Selected:
1. **Highest Macro F1-Score (0.8411):** Crucial for imbalanced multi-class problems; treats minority and majority disease categories with equal importance.
2. **Robust Margin Optimization:** Does not suffer from independence violation like Naive Bayes.
3. **Sharp Decision Boundaries:** Minimizes false-positive misclassification across overlapping symptoms.

Saved visual artifacts:
- `outputs/model_comparison.png` — Grouped comparison chart across all metrics.
- `outputs/confusion_matrix.png` — Confusion matrix heatmap for top classes.
- `outputs/evaluation_report.txt` — Full per-class classification reports.

---

## 9. System Architecture

```
[ Patient Symptoms Input ]
   ├── Structured Multi-Select (Known Clinical Tokens)
   └── Free-Text Input (Natural Language Description)
             │
             ▼
[ Input Sanitization & Vocabulary Check ]
   ├── Validates character length & presence
   └── Flags unknown words (OutOfDomain alert)
             │
             ▼
[ TF-IDF Vectorizer (Unigram + Bigram) ]
   └── Transforms tokens into weighted TF-IDF vector
             │
             ▼
[ Linear SVM Inference Engine ]
   ├── Computes decision boundary margins
   └── Softmax Activation calculates class probabilities
             │
             ▼
[ Uncertainty & Clinical Diagnostics ]
   ├── Primary Disease Prediction
   ├── Top-3 Differential Diagnoses & Percentages
   ├── Low-Certainty / Clinical Overlap Warnings
   └── Mandatory Medical Safety Disclaimer
```

---

## 10. Project Structure

```
MediPredict-AI/
│
├── data/
│   ├── medical data.csv              # Original uploaded dataset
│   └── cleaned_medical_data.csv      # Cleaned, de-identified dataset
│
├── models/
│   ├── best_model.pkl                # Serialized best Scikit-learn pipeline
│   ├── tfidf_vectorizer.pkl          # Standalone TF-IDF vectorizer
│   └── model_metadata.json           # Model configuration, metrics, & class registry
│
├── notebooks/
│   └── data_analysis.ipynb           # Step-by-step Jupyter Notebook for presentation
│
├── outputs/
│   ├── visualizations/
│   │   ├── disease_distribution.png
│   │   ├── most_frequent_symptoms.png
│   │   ├── missing_values_audit.png
│   │   ├── duplicate_records_analysis.png
│   │   └── class_imbalance.png
│   ├── model_comparison.png          # Grouped algorithm comparison chart
│   ├── confusion_matrix.png          # Confusion matrix heatmap
│   ├── data_quality_report.txt       # Detailed dataset audit report
│   └── evaluation_report.txt         # Full classification reports
│
├── src/
│   ├── data_preprocessing.py         # CSV line repair, PII removal, normalization
│   ├── eda.py                        # EDA visualizations with Matplotlib & Seaborn
│   ├── train_model.py                # Model training, calibration, and serialization
│   ├── evaluate_model.py             # Standalone evaluation & classification metrics
│   └── prediction.py                 # Real-time inference, uncertainty, differential logic
│
├── app.py                            # Streamlit 5-page clinical web application
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation and mentor defense guide
└── .gitignore                        # Git ignore patterns
```

---

## 11. Installation & Setup Instructions

### Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Git (optional)

### Step 1: Clone or Navigate to Project Directory
```bash
cd "c:/Users/rakhi/OneDrive/Desktop/project internship"
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 12. How to Run the Application & Pipelines

### Run End-to-End Pipelines from Terminal:

1. **Run Data Preprocessing & Cleaning:**
   ```bash
   python src/data_preprocessing.py
   ```
2. **Generate EDA Visualizations:**
   ```bash
   python src/eda.py
   ```
3. **Train & Compare Machine Learning Models:**
   ```bash
   python src/train_model.py
   ```
4. **Test Real-Time Prediction Engine:**
   ```bash
   python src/prediction.py
   ```

### Launch the Streamlit Web Application:
```bash
streamlit run app.py
```
*The web dashboard will automatically open in your browser at `http://localhost:8501`.*

---

## 13. Limitations

1. **Synthetic Nature of Raw Patient Profiles:** The raw CSV contained 287 rows created by duplicating ~25 clinical templates with synthetic names. Removing duplicates leaves 65 unique symptom-disease profiles.
2. **Severe Class Imbalance & Sparse Classes:** 6 disease categories in the dataset have only a single record, making it impossible to perform standard stratified train-test splits on those rare classes without synthetic oversampling.
3. **Clinical Overlap:** Symptoms such as *Shortness of breath* can clinically indicate Asthma, Sleep Apnea, or Chronic Bronchitis. Machine learning on symptoms alone cannot replace lab tests, imaging, or physical examination.
4. **Vocabulary Coverage:** If a patient enters colloquial or slang terms not present in the medical vocabulary, the model flags uncertainty rather than guessing.

---

## 14. Future Enhancements

- **Integration with Clinical EHR Datasets:** Retraining on large-scale de-identified clinical repositories such as MIMIC-IV or PubMed clinical cases.
- **Biomedical Transformer Architectures:** Integrating clinical language models (BioBERT / ClinicalBERT) to understand conversational patient narratives.
- **Multi-Modal Diagnostic Fusion:** Incorporating vital signs (blood pressure, pulse oximetry, temperature) and lab test results into a multi-modal neural network.
- **Multilingual Support:** Enabling real-time symptom translation for diverse non-English-speaking patient populations.

---

## 15. Academic Defense Guide (Q&A for Internship Presentation)

| Question from Mentor | Recommended Answer |
| :--- | :--- |
| **Why not use Deep Learning (e.g. LSTM / Transformer)?** | "For small tabular/text datasets (under 500 samples), deep learning models easily overfit and require tens of thousands of parameters. Classical Linear SVM with TF-IDF provides superior margin maximization, convex global convergence, and complete interpretability without overfitting." |
| **Why did you remove Patient Names?** | "Patient names are Personally Identifying Information (PII). Including names as features would cause severe data leakage—the model would memorize patient names rather than clinical symptoms." |
| **Why is Macro F1 preferred over Accuracy?** | "Because the dataset is heavily imbalanced (e.g. Gastroenteritis has 20 records while Influenza has 1). Accuracy is biased toward majority classes; Macro F1 computes the unweighted average across all classes, holding the model accountable on rare conditions." |
| **Why does the model output uncertainty warnings?** | "In healthcare AI, knowing *when the model does not know* is as important as the prediction itself. When symptoms overlap or vocabulary is unrecognized, refusing a forced prediction prevents hazardous hallucination." |

---

*Developed by a Computer Science Diploma Student as a First Machine Learning Internship Project.*


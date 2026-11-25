MediPredict AI: Machine Learning-Based Clinical Symptom Classification & Disease Prediction System
Project Overview

MediPredict AI has been developed as an end-to-end, functional, and interpretable AI/ML project. It goes beyond a simple frontend prototype to include an authentic, data-audited machine learning pipeline, exploratory data analysis, three trained and benchmarked algorithms, uncertainty diagnostics, and a responsive 5-page Streamlit web dashboard.

1. Dataset Audit & Data Hygiene Findings

An in-depth programmatic audit was conducted on the provided medical data.csv:

Metric / Audit Parameter	Raw Dataset	Cleaned Dataset	Cleaning Decision & Rationale
Total Rows	287	238	Removed 33 empty rows, 1 placeholder, 2 corrupted records.
Total Columns	10	5	Dropped 3 empty columns (Unnamed: 7, 8, 9) and 2 PII columns.
PII Columns	Name, DateOfBirth	None	Stripped to preserve patient privacy and prevent data leakage.
Line-Wrap Fragmentation	11 split rows	0	Automated line reconstruction merged orphaned fragments (e.g. ,,,of breath and ,,,,Syndrome).
Typographical Noise	69 raw labels	36 normalized classes	Standardized spelling (e.g. Pheumonia 
→
→ Pneumonia, Coronary ArteryDisease 
→
→ Coronary Artery Disease).
Conflicting Labels	Rows 286/287	Filtered	Excluded corrupted labels where food poisoning or eye strain was mislabeled as muscle strain.

The data audit summary is preserved in data_quality_report.txt.

2. Exploratory Data Analysis (EDA)

All high-resolution EDA figures (300 DPI) were generated using Matplotlib and Seaborn with a healthcare color palette:

disease_distribution.png: Visualizes the volume of patient cases across all 36 disease classes.
most_frequent_symptoms.png: Frequency ranking of individual clinical symptoms (Fatigue, Cough, Fever, Nausea, Shortness of breath, etc.).
missing_values_audit.png: Missingness bar chart showing null rates in raw columns before cleaning.
duplicate_records_analysis.png: Visual audit comparing unique symptom-disease profiles against synthetic repetitions.
class_imbalance.png: Categorization of diseases into support tiers (High 
≥
10
≥10, Moderate 
5
−
9
5−9, Sparse 
2
−
4
2−4, and Single 
=
1
=1).
3. Machine Learning Algorithms & Benchmark Evaluation

Using Symptoms (
𝑋
X) as the input text and Disease (
𝑦
y) as the target, features were extracted using a TF-IDF Vectorizer (unigrams + bigrams, English stop-word filtering, sublinear TF scaling).

Three supervised classification algorithms were trained and evaluated on an honest stratified test split:

Algorithm	Test Accuracy	Precision (Macro)	Recall (Macro)	Macro F1-Score	Weighted F1-Score
Linear SVM (Selected Best)	93.10%	0.8250	0.8667	0.8411	0.9032
Logistic Regression	93.10%	0.8250	0.8667	0.8411	0.9032
Multinomial Naive Bayes	84.48%	0.6409	0.7000	0.6630	0.7886
Why Linear SVM Was Selected:
High-Dimensional Text Sparsity: Linear SVM constructs maximum-margin separating hyperplanes that excel in sparse TF-IDF spaces.
Superior Macro F1 (0.8411 vs 0.6630): Naive Bayes assumes independent symptom probabilities, which fails when clinical symptoms naturally co-occur (e.g. fever + chills). Linear SVM treats rare and common diseases with balanced penalization.
Calibrated Confidence: Geometric decision values are mapped through a Softmax function to yield calibrated relative confidence scores.

Visual evaluation artifacts:

model_comparison.png — Grouped algorithm comparison bar chart.
confusion_matrix.png — Normalized confusion matrix heatmap.
evaluation_report.txt — Detailed classification reports.
best_model.pkl & tfidf_vectorizer.pkl — Saved models.
4. Prediction Engine & Ethical Guardrails

The inference engine in prediction.py implements the following features:

Dual Input Modes: Supports both multi-select choices from recognized clinical symptoms and free-text narrative descriptions.
Vocabulary Coverage Validation: Checks whether input contains recognizable clinical tokens from the TF-IDF vocabulary. If gibberish or non-clinical text is entered, it refuses to make a forced prediction and issues an informative warning.
Differential Reasoning: Displays the top 3 candidate disease categories with calibrated percentage distributions.
Uncertainty Diagnostics: Automatically raises an advisory when prediction confidence is low or when overlapping symptom profiles closely compete.
Ethical Safeguards: Displays a medical disclaimer and strictly excludes medication prescriptions.
5. Streamlit Web Application (app.py)

A modern, responsive healthcare dashboard styled with subtle teal and slate blue accents:

Page 1: 🏠 Home — Project vision, key statistics cards, 4-step workflow walkthrough, and direct navigation buttons.
Page 2: 🩺 Disease Prediction — Interactive symptom multi-select, free-text box, real-time prediction card, confidence score, differential candidates progress bars, TF-IDF matched tokens, and uncertainty alerts.
Page 3: 📊 Data Analytics — 4 tabs covering disease distribution, top 15 symptoms, data cleaning audit, and an interactive cleaned dataset explorer with CSV download.
Page 4: 📈 Model Performance — Interactive algorithm benchmark table, model comparison chart, confusion matrix, and model selection justification.
Page 5: ℹ️ About Project — Problem statement, technology stack, internship defense Q&A, and clinical limitations.
6. Project Structure
MediPredict-AI/
│
├── data/
│   ├── medical data.csv              # Original uploaded CSV
│   └── cleaned_medical_data.csv      # Cleaned and de-identified dataset (238 rows)
│
├── models/
│   ├── best_model.pkl                # Trained Linear SVM Scikit-learn pipeline
│   ├── tfidf_vectorizer.pkl          # Serialized TF-IDF vectorizer
│   └── model_metadata.json           # Model configuration, metrics, & class registry
│
├── notebooks/
│   └── data_analysis.ipynb           # Step-by-step presentation Jupyter Notebook
│
├── outputs/
│   ├── visualizations/
│   │   ├── disease_distribution.png
│   │   ├── most_frequent_symptoms.png
│   │   ├── missing_values_audit.png
│   │   ├── duplicate_records_analysis.png
│   │   └── class_imbalance.png
│   ├── model_comparison.png          # Algorithm comparison chart
│   ├── confusion_matrix.png          # Confusion matrix heatmap
│   ├── data_quality_report.txt       # Dataset audit report
│   └── evaluation_report.txt         # Test-set classification report
│
├── src/
│   ├── data_preprocessing.py         # Line repair, PII removal, normalization
│   ├── eda.py                        # EDA visualizations generator
│   ├── train_model.py                # Pipeline construction, training, and benchmarking
│   ├── evaluate_model.py             # Standalone model evaluation module
│   └── prediction.py                 # Real-time inference engine and uncertainty logic
│
├── app.py                            # Streamlit 5-page clinical web application
├── requirements.txt                  # Python dependencies
├── README.md                         # Detailed project documentation and defense guide
└── .gitignore                        # Git ignore rules
7. How to Run the Project
1. Execute the Individual Pipeline Modules

To re-run any stage from your terminal or PowerShell:

powershell
# 1. Clean the dataset and generate the audit report
python src/data_preprocessing.py
# 2. Generate all exploratory data analysis visualizations
python src/eda.py
# 3. Train all three algorithms, compare them, and save the best model
python src/train_model.py
# 4. Run standalone model evaluation
python src/evaluate_model.py
# 5. Test real-time prediction and uncertainty handling
python src/prediction.py
2. Launch the Streamlit Web Application

To start the web application and open the dashboard:

powershell
streamlit run app.py
r
The app will launch in your browser at http://localhost:8501.

8. Quick Presentation Defense Guide (For Your Internship Mentor)
Presentation Question	Concise Defense Answer
Why did you choose TF-IDF with N-Grams?	"Clinical symptoms often rely on word pairs (e.g. 'chest pain' vs 'joint pain'). TF-IDF unigrams and bigrams capture this contextual pairing while penalizing generic words."
Why did Linear SVM outperform Naive Bayes?	"Naive Bayes assumes symptoms are mutually independent. In medicine, symptoms co-occur correlatedly (such as fever and chills). Linear SVM makes no independence assumptions and finds the optimal maximum-margin hyperplane in sparse text space."
Why not report accuracy alone?	"The dataset exhibits severe class imbalance (Gastroenteritis has 20 records, while 6 classes have only 1 record). Accuracy can be misleadingly high if a model favors majority classes; Macro F1 weights all classes equally."
How does the system handle unfamiliar input?	"The model checks vocabulary coverage before inference. If input words fall outside the clinical dictionary or show high ambiguity, it outputs an uncertainty warning rather than forcing an unreliable prediction."
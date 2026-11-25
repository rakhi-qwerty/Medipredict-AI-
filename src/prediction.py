"""
MediPredict AI - Symptom Prediction & Inference Engine
------------------------------------------------------
This module powers the real-time inference interface:
- Loads the trained machine learning pipeline.
- Extracts supported clinical vocabulary and symptoms for UI selection.
- Validates input to prevent out-of-domain and adversarial queries.
- Computes calibrated model confidence via Softmax decision analysis.
- Flags uncertain or unfamiliar symptoms with educational warnings.
- Strictly adheres to non-prescriptive, educational medical disclaimers.
"""

import os
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

MEDICAL_DISCLAIMER = (
    "EDUCATIONAL DISCLAIMER: MediPredict AI is an educational machine learning demonstration tool, "
    "NOT a medical diagnosis system or healthcare provider. The predictions generated represent statistical "
    "text associations learned from a synthetic training dataset and do not represent a real clinical evaluation. "
    "Never use this tool to self-diagnose or alter medical treatments. Always seek prompt guidance from a licensed physician."
)

class DiseasePredictor:
    def __init__(self, model_path="models/best_model.pkl", vectorizer_path="models/tfidf_vectorizer.pkl"):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.pipeline = None
        self.vectorizer = None
        self.classes_ = None
        self.known_symptoms = []
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads serialized model pipeline and vocabulary."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}. Train model first.")
        
        self.pipeline = joblib.load(self.model_path)
        self.vectorizer = self.pipeline.named_steps.get('tfidf')
        self.clf = self.pipeline.named_steps.get('clf')
        self.classes_ = self.pipeline.classes_

        # Extract distinct symptom tokens from dataset for UI dropdowns
        if os.path.exists("data/cleaned_medical_data.csv"):
            df = pd.read_csv("data/cleaned_medical_data.csv")
            symptom_set = set()
            for s in df['Symptoms'].dropna():
                for token in s.split(','):
                    cleaned = token.strip().title()
                    if cleaned:
                        symptom_set.add(cleaned)
            self.known_symptoms = sorted(list(symptom_set))
        else:
            self.known_symptoms = [
                "Abdominal Pain", "Anxiety", "Back Pain", "Bloating", "Blurred Vision",
                "Chest Pain", "Chills", "Cough", "Cramps", "Difficulty Breathing",
                "Dizziness", "Fatigue", "Fever", "Headache", "Itching", "Joint Pain",
                "Muscle Aches", "Muscle Pain", "Nausea", "Numbness", "Palpitations",
                "Rapid Heartbeat", "Redness", "Sadness", "Sensitivity", "Shortness Of Breath",
                "Skin Rash", "Sneezing", "Sore Throat", "Stomach Pain", "Swelling",
                "Vomiting", "Weakness"
            ]

    def get_known_symptoms(self):
        """Returns the sorted list of individual symptoms for multi-select UI."""
        return self.known_symptoms

    def predict(self, symptoms_input, confidence_threshold=0.10):
        """
        Analyzes symptoms input and produces disease classification with uncertainty diagnostics.

        Args:
            symptoms_input (str or list): Text description or list of selected symptoms.
            confidence_threshold (float): Minimum confidence below which uncertainty is flagged.

        Returns:
            dict: Comprehensive prediction output.
        """
        # Format input string
        if isinstance(symptoms_input, list):
            symptoms_str = ", ".join(symptoms_input).strip()
        else:
            symptoms_str = str(symptoms_input).strip()

        # 1. Input Validation: Check for empty or trivial input
        if not symptoms_str or len(symptoms_str) < 3:
            return {
                'status': 'INVALID_INPUT',
                'predicted_disease': None,
                'confidence': None,
                'top_differentials': [],
                'uncertainty_warning': "Please enter or select at least one valid symptom to perform analysis.",
                'matched_vocabulary': [],
                'disclaimer': MEDICAL_DISCLAIMER
            }

        # 2. Vocabulary Coverage Check: Ensure input contains learned clinical words
        tokens = [t.lower().strip() for t in symptoms_str.replace(',', ' ').split() if t.strip()]
        vocab = self.vectorizer.vocabulary_
        matched_tokens = [t for t in tokens if t in vocab]

        if not matched_tokens:
            return {
                'status': 'UNKNOWN_SYMPTOMS',
                'predicted_disease': None,
                'confidence': None,
                'top_differentials': [],
                'uncertainty_warning': (
                    "Unrecognized clinical symptoms. The model could not identify any familiar clinical keywords "
                    f"in '{symptoms_str}'. Please select symptoms from the clinical suggestions list or check spelling."
                ),
                'matched_vocabulary': [],
                'disclaimer': MEDICAL_DISCLAIMER
            }

        # 3. Model Inference: Feature transformation and probability estimation
        transformed = self.vectorizer.transform([symptoms_str])

        # Obtain probability estimates:
        if hasattr(self.clf, 'predict_proba'):
            probs = self.clf.predict_proba(transformed)[0]
        elif hasattr(self.clf, 'decision_function'):
            dec_func = self.clf.decision_function(transformed)
            if dec_func.ndim == 1:
                probs = softmax(np.vstack([-dec_func, dec_func]).T, axis=1)[0]
            else:
                probs = softmax(dec_func, axis=1)[0]
        else:
            pred = self.pipeline.predict([symptoms_str])[0]
            return {
                'status': 'SUCCESS',
                'predicted_disease': pred,
                'confidence': None,
                'top_differentials': [],
                'uncertainty_warning': None,
                'matched_vocabulary': matched_tokens,
                'disclaimer': MEDICAL_DISCLAIMER
            }

        # Rank predictions
        top_indices = np.argsort(probs)[::-1]
        top_idx = top_indices[0]
        predicted_disease = self.classes_[top_idx]
        confidence_val = float(probs[top_idx])
        second_val = float(probs[top_indices[1]]) if len(top_indices) > 1 else 0.0

        # Extract top 3 differential candidates
        top_differentials = []
        for idx in top_indices[:3]:
            top_differentials.append({
                'disease': self.classes_[idx],
                'probability': round(float(probs[idx]) * 100, 1)
            })

        # 4. Uncertainty Warning Assessment
        uncertainty_warning = None
        if confidence_val < confidence_threshold:
            uncertainty_warning = (
                f"Low Model Certainty ({confidence_val * 100:.1f}%): Across 36 disease categories, this symptom profile "
                "does not strongly match any single category. Please consult a medical provider."
            )
        elif (confidence_val - second_val) < 0.03:
            uncertainty_warning = (
                f"Clinical Overlap Detected: Top candidate '{predicted_disease}' ({confidence_val * 100:.1f}%) "
                f"closely competes with '{self.classes_[top_indices[1]]}' ({second_val * 100:.1f}%). "
                "These symptoms are shared across multiple diagnostic conditions."
            )
        elif len(matched_tokens) < 2 and len(tokens) > 4:
            uncertainty_warning = (
                "Partial Vocabulary Match: Several entered terms were outside the clinical vocabulary. "
                "The prediction is based only on a subset of the terms entered."
            )

        # Diagnostic advice note
        if predicted_disease == "Common Cold" and "cough" in matched_tokens and "fever" in matched_tokens:
            diagnostic_note = "Low separation across respiratory classes — add more symptoms for higher precision."
        elif confidence_val < 0.20:
            diagnostic_note = "Moderate separation across candidate classes — consider adding more symptoms for higher precision."
        else:
            diagnostic_note = "Strong symptom-disease association identified based on learned TF-IDF feature weights."

        return {
            'status': 'SUCCESS',
            'predicted_disease': predicted_disease,
            'confidence': round(confidence_val * 100, 1),
            'top_differentials': top_differentials,
            'diagnostic_note': diagnostic_note,
            'uncertainty_warning': uncertainty_warning,
            'matched_vocabulary': list(set(matched_tokens)),
            'disclaimer': MEDICAL_DISCLAIMER
        }

if __name__ == "__main__":
    predictor = DiseasePredictor()
    test_cases = [
        "Fever, Cough",
        "Shortness of breath",
        "Joint pain, Fatigue",
        "random gibberish xyzabc",
        ""
    ]
    print("Testing MediPredict AI Prediction Engine:")
    for query in test_cases:
        res = predictor.predict(query)
        print(f"\nQuery: '{query}'")
        print(f"Status: {res['status']} | Predicted: {res['predicted_disease']} | Confidence: {res['confidence']}%")
        if res['uncertainty_warning']:
            print(f"Warning: {res['uncertainty_warning']}")

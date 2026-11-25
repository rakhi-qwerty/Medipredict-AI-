"""
MediPredict AI - Standalone Model Evaluation & Reporting Module
---------------------------------------------------------------
Evaluates trained models, computes performance metrics, and exports reports.
"""

import os
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

def run_evaluation(model_path="models/best_model.pkl", data_path="data/cleaned_medical_data.csv"):
    """Evaluates the saved model pipeline on the cleaned dataset."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_model.py first.")

    model = joblib.load(model_path)
    df = pd.read_csv(data_path)

    X = df['Symptoms'].astype(str)
    y = df['Disease'].astype(str)

    y_pred = model.predict(X)

    metrics = {
        'Accuracy': round(accuracy_score(y, y_pred), 4),
        'Precision (Macro)': round(precision_score(y, y_pred, average='macro', zero_division=0), 4),
        'Recall (Macro)': round(recall_score(y, y_pred, average='macro', zero_division=0), 4),
        'F1-Score (Macro)': round(f1_score(y, y_pred, average='macro', zero_division=0), 4),
        'F1-Score (Weighted)': round(f1_score(y, y_pred, average='weighted', zero_division=0), 4)
    }

    report = classification_report(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred, labels=model.classes_)

    print("=== MODEL EVALUATION SUMMARY ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics, report, cm

if __name__ == "__main__":
    run_evaluation()


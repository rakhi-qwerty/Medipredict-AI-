"""
MediPredict AI - Exploratory Data Analysis (EDA) Module
-------------------------------------------------------
Generates comprehensive clinical data visualizations using Matplotlib & Seaborn.
Visualizations cover:
- Disease class distribution & records per disease.
- Most frequent individual symptoms.
- Missing values in raw dataset.
- Duplicate records & synthetic redundancy audit.
- Severe class imbalance analysis & sample support per class.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Apply professional healthcare aesthetic
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
HEALTHCARE_PALETTE = ['#0f766e', '#0284c7', '#38bdf8', '#0d9488', '#14b8a6', '#64748b']

def plot_disease_distribution(df, output_dir="outputs/visualizations"):
    """Visualizes number of records per disease label."""
    plt.figure(figsize=(12, 10))
    disease_counts = df['Disease'].value_counts()
    
    ax = sns.barplot(
        x=disease_counts.values,
        y=disease_counts.index,
        palette='mako',
        hue=disease_counts.index,
        legend=False
    )
    plt.title("MediPredict AI - Disease Distribution in Cleaned Dataset", fontsize=15, pad=15, weight='bold', color='#0f172a')
    plt.xlabel("Number of Patient Records", fontsize=12, labelpad=10)
    plt.ylabel("Disease Category", fontsize=12)
    
    # Add values at the end of each bar
    for i, v in enumerate(disease_counts.values):
        ax.text(v + 0.2, i, str(v), color='#1e293b', va='center', fontsize=10, weight='bold')

    plt.tight_layout()
    path = os.path.join(output_dir, "disease_distribution.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def plot_frequent_symptoms(df, output_dir="outputs/visualizations"):
    """Extracts and visualizes individual symptoms from combined symptom strings."""
    # Split comma-separated symptoms into individual symptoms
    symptom_list = []
    for s in df['Symptoms'].dropna():
        tokens = [t.strip().title() for t in s.split(',') if t.strip()]
        symptom_list.extend(tokens)
    
    symptom_series = pd.Series(symptom_list).value_counts().head(15)

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        x=symptom_series.values,
        y=symptom_series.index,
        palette='crest',
        hue=symptom_series.index,
        legend=False
    )
    plt.title("MediPredict AI - Top 15 Most Frequent Clinical Symptoms", fontsize=14, pad=15, weight='bold', color='#0f172a')
    plt.xlabel("Frequency Across Records", fontsize=11, labelpad=10)
    plt.ylabel("Symptom", fontsize=11)

    for i, v in enumerate(symptom_series.values):
        ax.text(v + 0.3, i, str(v), color='#0f172a', va='center', fontsize=10, weight='bold')

    plt.tight_layout()
    path = os.path.join(output_dir, "most_frequent_symptoms.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def plot_missing_values(raw_csv_path="data/medical data.csv", output_dir="outputs/visualizations"):
    """Visualizes missing values in the raw dataset."""
    df_raw = pd.read_csv(raw_csv_path)
    null_counts = df_raw.isnull().sum()
    null_counts = null_counts[null_counts > 0].sort_values(ascending=False)

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        x=null_counts.values,
        y=null_counts.index,
        palette='crest',
        hue=null_counts.index,
        legend=False
    )
    plt.title("MediPredict AI - Missing Values Count in Raw Dataset (Before Cleaning)", fontsize=13, pad=15, weight='bold', color='#0f172a')
    plt.xlabel("Number of Missing / Null Entries", fontsize=11, labelpad=10)
    plt.ylabel("Column Name", fontsize=11)

    for i, v in enumerate(null_counts.values):
        pct = (v / len(df_raw)) * 100
        ax.text(v + 2, i, f"{v} ({pct:.1f}%)", color='#0f172a', va='center', fontsize=10)

    plt.tight_layout()
    path = os.path.join(output_dir, "missing_values_audit.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def plot_duplicate_analysis(df, output_dir="outputs/visualizations"):
    """Visualizes duplicate vs unique records across raw and cleaned stages."""
    total_records = len(df)
    unique_profiles = df[['Symptoms', 'Disease']].drop_duplicates().shape[0]
    duplicate_profiles = total_records - unique_profiles

    labels = ['Unique Symptom-Disease Pairs', 'Redundant / Repeated Records']
    values = [unique_profiles, duplicate_profiles]
    colors = ['#0284c7', '#94a3b8']

    plt.figure(figsize=(7, 6))
    plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}, textprops={'fontsize': 11, 'weight': 'bold'})
    plt.title("MediPredict AI - Dataset Redundancy & Duplicate Audit", fontsize=13, pad=15, weight='bold', color='#0f172a')
    plt.tight_layout()
    path = os.path.join(output_dir, "duplicate_records_analysis.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def plot_class_imbalance(df, output_dir="outputs/visualizations"):
    """Analyzes the class imbalance tiers (sample availability per disease)."""
    counts = df['Disease'].value_counts()
    tier_well = (counts >= 10).sum()
    tier_moderate = ((counts >= 5) & (counts < 10)).sum()
    tier_sparse = ((counts >= 2) & (counts < 5)).sum()
    tier_single = (counts == 1).sum()

    tiers = pd.Series({
        'High Support (≥10 samples)': tier_well,
        'Moderate Support (5-9 samples)': tier_moderate,
        'Sparse Support (2-4 samples)': tier_sparse,
        'Extremely Sparse (1 sample only)': tier_single
    })

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        x=tiers.values,
        y=tiers.index,
        palette='viridis',
        hue=tiers.index,
        legend=False
    )
    plt.title("MediPredict AI - Disease Class Representation & Imbalance Tiers", fontsize=13, pad=15, weight='bold', color='#0f172a')
    plt.xlabel("Number of Disease Classes in Tier", fontsize=11, labelpad=10)
    plt.ylabel("Sample Representation Tier", fontsize=11)

    for i, v in enumerate(tiers.values):
        ax.text(v + 0.2, i, f"{v} diseases", color='#0f172a', va='center', fontsize=10, weight='bold')

    plt.tight_layout()
    path = os.path.join(output_dir, "class_imbalance.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def generate_all_eda(cleaned_csv="data/cleaned_medical_data.csv", raw_csv="data/medical data.csv", output_dir="outputs/visualizations"):
    """Runs all EDA visualizers and outputs graphs to disk."""
    os.makedirs(output_dir, exist_ok=True)
    df_clean = pd.read_csv(cleaned_csv)
    print("Generating EDA visualizations...")

    plot_disease_distribution(df_clean, output_dir)
    plot_frequent_symptoms(df_clean, output_dir)
    plot_missing_values(raw_csv, output_dir)
    plot_duplicate_analysis(df_clean, output_dir)
    plot_class_imbalance(df_clean, output_dir)
    print("All EDA visualizations successfully generated!")

if __name__ == "__main__":
    generate_all_eda()

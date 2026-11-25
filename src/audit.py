import pandas as pd
import numpy as np

def run_audit(csv_path="data/medical data.csv"):
    print("=" * 60)
    print("MEDIPREDICT AI - COMPREHENSIVE DATASET AUDIT")
    print("=" * 60)

    # 1. Raw file inspection
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        raw_lines = f.readlines()
    print(f"Total raw lines in file: {len(raw_lines)}")

    df_raw = pd.read_csv(csv_path)
    print(f"Raw DataFrame shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    print(f"Raw columns: {df_raw.columns.tolist()}")

    # 2. Empty columns
    empty_cols = [c for c in df_raw.columns if df_raw[c].isnull().all()]
    print(f"\nCompletely empty columns ({len(empty_cols)}): {empty_cols}")

    # 3. Completely blank rows
    df_no_empty_cols = df_raw.drop(columns=empty_cols)
    blank_rows = df_no_empty_cols.isnull().all(axis=1).sum()
    print(f"Completely blank rows: {blank_rows}")

    # 4. Filter non-empty rows
    df_valid = df_no_empty_cols[~df_no_empty_cols.isnull().all(axis=1)].copy()
    print(f"Rows after dropping completely blank rows: {len(df_valid)}")

    # 5. Missing values per column
    print("\nMissing values in remaining rows:")
    for col in df_valid.columns:
        print(f"  - {col}: {df_valid[col].isnull().sum()} nulls ({df_valid[col].isnull().mean():.1%})")

    # 6. Check rows with missing Symptoms or Disease
    null_symptoms = df_valid[df_valid['Symptoms'].isnull()]
    null_disease = df_valid[df_valid['Disease'].isnull()]
    print(f"\nRows with missing Symptoms: {len(null_symptoms)}")
    print(f"Rows with missing Disease: {len(null_disease)}")

    # 7. Broken / fragmented lines check
    print("\nInspecting fragmented rows (e.g., partial words, shifted columns):")
    for idx, row in df_valid.iterrows():
        s = str(row['Symptoms'])
        d = str(row['Disease'])
        c = str(row['Causes'])
        if s.startswith('e ') or s.startswith('of ') or s == 'eathing' or 'breat' in s or len(s) < 5 or d in ['Syndrome', 'Disease', 'Infection']:
            print(f"  Row {idx}: Symptoms={repr(s)} | Disease={repr(d)} | Causes={repr(c)}")

    # 8. Unique raw disease labels
    print(f"\nTotal unique raw disease strings: {df_valid['Disease'].nunique(dropna=False)}")
    print("\nDisease distribution (Raw):")
    print(df_valid['Disease'].value_counts(dropna=False).to_string())

    # 9. Duplicate records check
    print("\nDuplicate records check:")
    print(f"  - Exact duplicates (all columns): {df_valid.duplicated().sum()}")
    print(f"  - Duplicates on (Symptoms, Disease): {df_valid.duplicated(subset=['Symptoms', 'Disease']).sum()}")

    # 10. Conflicting mappings (same symptom -> multiple diseases)
    print("\nSymptom to Disease mappings:")
    grouped = df_valid.dropna(subset=['Symptoms', 'Disease']).groupby('Symptoms')['Disease'].unique()
    conflicts = {s: d for s, d in grouped.items() if len(d) > 1}
    print(f"Symptoms with conflicting/multiple diseases: {len(conflicts)}")
    for sym, dis in list(conflicts.items())[:10]:
        print(f"  - '{sym}': {list(dis)}")

if __name__ == "__main__":
    run_audit()


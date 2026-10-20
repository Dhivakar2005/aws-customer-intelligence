"""
Step 1: Inspect the Raw Telco Customer Churn Dataset.
Explores dataset shape, columns, missing values, and churn label balance.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
raw_file = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

if not raw_file.exists():
    raw_file = Path("Telco-Customer-Churn.csv")

if not raw_file.exists():
    raise FileNotFoundError(f"Raw dataset not found at: {raw_file}")

df = pd.read_csv(raw_file)

print("=" * 60)
print("      TELCO CUSTOMER CHURN DATASET INSPECTION")
print("=" * 60)
print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

print("First 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values per column:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No NaN values detected.")

print("\nChurn Distribution:")
print(df["Churn"].value_counts(dropna=False))
print(df["Churn"].value_counts(normalize=True).apply(lambda x: f"{x:.2%}"))
print("=" * 60)


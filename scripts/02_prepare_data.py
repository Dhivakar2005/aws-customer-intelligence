"""
Step 2: Clean, Encode, and Split Dataset for Training & SageMaker.
Outputs:
- data/processed/telco_cleaned.csv
- data/processed/train.csv
- data/processed/test.csv
- data/sagemaker/train_sagemaker.csv (headerless)
- data/sagemaker/test_sagemaker.csv (headerless)
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
raw_file = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
if not raw_file.exists():
    raw_file = Path("Telco-Customer-Churn.csv")

out_processed = BASE_DIR / "data" / "processed"
out_sagemaker = BASE_DIR / "data" / "sagemaker"
out_processed.mkdir(parents=True, exist_ok=True)
out_sagemaker.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(raw_file)
print(f"Original shape: {df.shape}")

# Drop customerID identifier
df = df.drop(columns=["customerID"])

# TotalCharges conversion: empty strings become NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"Missing TotalCharges after conversion: {df['TotalCharges'].isna().sum()}")

# Drop missing TotalCharges (tenure == 0 rows)
df = df.dropna(subset=["TotalCharges"]).copy()

# Map binary churn target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# Save cleaned base table
df.to_csv(out_processed / "telco_cleaned.csv", index=False)

# One-hot encode categoricals (45 features)
X = pd.get_dummies(df.drop(columns=["Churn"]), drop_first=False, dtype=int)
y = df["Churn"]

# Stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nCleaned dataset shape: {df.shape}")
print(f"Number of model features: {X.shape[1]}")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")

# Prepend target label column 'Churn' as 1st column for SageMaker XGBoost
train_df = X_train.copy()
train_df.insert(0, "Churn", y_train)

test_df = X_test.copy()
test_df.insert(0, "Churn", y_test)

# Processed with headers
train_df.to_csv(out_processed / "train.csv", index=False)
test_df.to_csv(out_processed / "test.csv", index=False)
print("Saved processed CSVs with headers to data/processed/")

# Headerless CSVs for SageMaker S3 ingestion
train_df.to_csv(out_sagemaker / "train_sagemaker.csv", index=False, header=False)
test_df.to_csv(out_sagemaker / "test_sagemaker.csv", index=False, header=False)
print("Saved headerless CSVs for SageMaker S3 to data/sagemaker/")


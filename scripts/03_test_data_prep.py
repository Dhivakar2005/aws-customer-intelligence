"""
Step 3: Extract Model Input Features & Ground Truth Labels for Evaluation.
Outputs:
- data/processed/test_labels.csv
- data/sagemaker/test_features_sagemaker.csv (45 features, headerless)
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
test_file = BASE_DIR / "data" / "processed" / "test.csv"
if not test_file.exists():
    test_file = Path("test.csv")

out_processed = BASE_DIR / "data" / "processed"
out_sagemaker = BASE_DIR / "data" / "sagemaker"
out_processed.mkdir(parents=True, exist_ok=True)
out_sagemaker.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(test_file)

# Save actual ground truth labels
df["Churn"].to_csv(out_processed / "test_labels.csv", index=False)

# Extract only the 45 features (no labels, no header) for SageMaker invocation
features = df.drop(columns=["Churn"])
features.to_csv(out_sagemaker / "test_features_sagemaker.csv", index=False, header=False)

print("=" * 60)
print("      SAGEMAKER TEST DATA PREPARATION COMPLETE")
print("=" * 60)
print(f"Number of test customers: {len(features)}")
print(f"Number of features per customer: {len(features.columns)} (Expected: 45)")
print(f"Saved: {out_processed / 'test_labels.csv'}")
print(f"Saved: {out_sagemaker / 'test_features_sagemaker.csv'}")
print("=" * 60)


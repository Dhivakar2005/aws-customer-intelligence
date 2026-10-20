"""
Step 5: Evaluate SageMaker Predictions vs Ground Truth.
Computes Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix.
Outputs:
- data/evaluation/churn_evaluation_results.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent

LABELS_FILE = BASE_DIR / "data" / "processed" / "test_labels.csv"
PREDICTIONS_FILE = BASE_DIR / "data" / "evaluation" / "test_sagemaker.csv.out"
RESULTS_FILE = BASE_DIR / "data" / "evaluation" / "churn_evaluation_results.csv"

# Fallback paths
if not LABELS_FILE.exists():
    LABELS_FILE = BASE_DIR / "test_labels.csv"
if not PREDICTIONS_FILE.exists():
    PREDICTIONS_FILE = BASE_DIR / "test_sagemaker.csv.out"

for f in [LABELS_FILE, PREDICTIONS_FILE]:
    if not f.exists():
        raise FileNotFoundError(f"Required file not found: {f}")

labels_df = pd.read_csv(LABELS_FILE)
actual_raw = labels_df.iloc[:, 0].astype(str).str.strip()
label_mapping = {"No": 0, "Yes": 1, "0": 0, "1": 1}
actual = actual_raw.map(label_mapping).astype(int).to_numpy()

pred_df = pd.read_csv(PREDICTIONS_FILE, header=None, dtype=str)
pred_raw = pred_df.iloc[:, 0].str.strip()

numeric = pd.to_numeric(pred_raw, errors="coerce")
if numeric.isna().any():
    raise ValueError("Non-numeric prediction detected in SageMaker output.")

values = numeric.to_numpy(dtype=float)

if np.all((values >= 0) & (values <= 1)):
    probabilities = values
    predicted = (probabilities >= 0.5).astype(int)
else:
    probabilities = None
    predicted = values.astype(int)

accuracy = accuracy_score(actual, predicted)
precision = precision_score(actual, predicted, zero_division=0)
recall = recall_score(actual, predicted, zero_division=0)
f1 = f1_score(actual, predicted, zero_division=0)
cm = confusion_matrix(actual, predicted, labels=[0, 1])

print("\n" + "=" * 60)
print("       SAGEMAKER CHURN MODEL EVALUATION REPORT")
print("=" * 60)
print(f"Evaluated customers   : {len(actual):,}")
print(f"Accuracy              : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision             : {precision:.4f}")
print(f"Recall                : {recall:.4f}")
print(f"F1-score              : {f1:.4f}")

if probabilities is not None:
    print(f"ROC-AUC               : {roc_auc_score(actual, probabilities):.4f}")

print("\nConfusion Matrix (Rows=Actual, Columns=Predicted):")
print(f"                 Predicted No   Predicted Yes")
print(f"Actual No             {cm[0, 0]:<15}{cm[0, 1]}")
print(f"Actual Yes            {cm[1, 0]:<15}{cm[1, 1]}")

print("\nDetailed Classification Report:")
print(
    classification_report(
        actual,
        predicted,
        target_names=["No Churn", "Churn"],
        zero_division=0,
    )
)

results = pd.DataFrame({
    "Actual_Churn": actual,
    "Predicted_Churn": predicted,
    "Actual_Label": np.where(actual == 1, "Yes", "No"),
    "Predicted_Label": np.where(predicted == 1, "Yes", "No"),
    "Correct_Prediction": actual == predicted,
})
if probabilities is not None:
    results["Churn_Probability"] = probabilities

RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(RESULTS_FILE, index=False)

print("=" * 60)
print(f"Customer-level evaluation saved to:\n  {RESULTS_FILE}")
print("=" * 60)


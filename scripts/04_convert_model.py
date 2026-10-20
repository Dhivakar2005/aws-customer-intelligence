"""
Step 4: Convert SageMaker XGBoost Binary Model to JSON.
Loads the legacy XGBoost binary artifact and saves it as xgboost_model.json
for local inference and SHAP explainability.
Outputs:
- models/xgboost_model.json
"""

from pathlib import Path
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
source = BASE_DIR / "models" / "artifacts" / "xgboost-model"
destination = BASE_DIR / "models" / "xgboost_model.json"

if not source.exists():
    source = BASE_DIR / "model_artifacts" / "xgboost-model"

if not source.exists():
    raise FileNotFoundError(f"Model file not found at: {source}")

print("=" * 60)
print(f"XGBoost version: {xgb.__version__}")
model = xgb.Booster()
model.load_model(str(source))

print("Legacy SageMaker model loaded successfully.")
print(f"Number of model features: {model.num_features()}")

destination.parent.mkdir(parents=True, exist_ok=True)
model.save_model(str(destination))

print(f"Converted model saved to: {destination}")
print(f"File size: {destination.stat().st_size:,} bytes")

# Verification check
verified = xgb.Booster()
verified.load_model(str(destination))
print(f"Verified JSON model feature count: {verified.num_features()}")
print("=" * 60)


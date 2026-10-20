"""
Step 6: AI-Assisted Customer Churn Explainer with Amazon Bedrock (Nova Lite).
Selects high-risk customers and produces executive risk summaries,
driver analysis, retention actions, and customer outreach scripts.
"""

from pathlib import Path
import json
import boto3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = BASE_DIR / "data" / "processed" / "test.csv"
RESULTS_FILE = BASE_DIR / "data" / "evaluation" / "churn_evaluation_results.csv"

# Fallback paths
if not TEST_FILE.exists():
    TEST_FILE = BASE_DIR / "test.csv"
if not RESULTS_FILE.exists():
    RESULTS_FILE = BASE_DIR / "churn_evaluation_results.csv"

REGION = "ap-south-1"
MODEL_ID = "apac.amazon.nova-lite-v1:0"

customers = pd.read_csv(TEST_FILE)
results = pd.read_csv(RESULTS_FILE)

probabilities = pd.to_numeric(results["Churn_Probability"])
idx = probabilities.idxmax()
customer = customers.loc[idx]
probability = float(probabilities.loc[idx])

profile = {
    "Tenure": f"{int(customer['tenure'])} months",
    "Monthly charges": f"${float(customer['MonthlyCharges']):.2f}",
    "Total charges": f"${float(customer['TotalCharges']):.2f}",
    "Senior citizen": "Yes" if int(customer["SeniorCitizen"]) == 1 else "No",
}

prompt = f"""
You are a senior customer retention strategist.
Analyze the following high-risk customer identified by our AWS SageMaker XGBoost model:

Churn probability: {probability:.1%}
Customer profile: {json.dumps(profile)}

Provide:
1. Executive Risk Assessment
2. Top Underlying Drivers
3. Three Targeted Retention Interventions
4. Ready-to-Send Outreach Message
"""

client = boto3.client("bedrock-runtime", region_name=REGION)
response = client.converse(
    modelId=MODEL_ID,
    messages=[{"role": "user", "content": [{"text": prompt}]}],
    inferenceConfig={"maxTokens": 500, "temperature": 0.2},
)

answer = response["output"]["message"]["content"][0]["text"]
print("\n" + "=" * 60)
print("     AMAZON BEDROCK RETENTION ADVISORY (NOVA LITE)")
print("=" * 60)
print(f"Customer Index: {idx} | Churn Probability: {probability:.1%}")
print("-" * 60)
print(answer)
print("=" * 60)


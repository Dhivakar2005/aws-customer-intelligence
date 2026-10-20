"""
Step 7: Amazon Bedrock Connectivity and Access Verification.
Tests the converse API against apac.amazon.nova-lite-v1:0 in ap-south-1.
"""

import boto3
from botocore.exceptions import ClientError

REGION = "ap-south-1"
MODEL_ID = "apac.amazon.nova-lite-v1:0"

print(f"Connecting to Amazon Bedrock ({REGION}) with model: {MODEL_ID}...")
client = boto3.client("bedrock-runtime", region_name=REGION)

try:
    response = client.converse(
        modelId=MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "text": (
                            "Test connectivity. Give 3 quick indicators of telecom churn."
                        )
                    }
                ],
            }
        ],
        inferenceConfig={"maxTokens": 150, "temperature": 0.2},
    )
    answer = response["output"]["message"]["content"][0]["text"]
    print("\nSUCCESS: Bedrock connection established!")
    print("\nModel response sample:")
    print("-" * 50)
    print(answer)
    print("-" * 50)
except ClientError as error:
    print("\nBedrock request failed:")
    print(error)


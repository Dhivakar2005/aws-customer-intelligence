"""
Customer Intelligence AI Platform
----------------------------------
End-to-end Enterprise Machine Learning application for customer churn prediction,
risk segmentation, and retention recommendation powered by AWS SageMaker (XGBoost)
and Amazon Bedrock (Nova Lite).
"""

from pathlib import Path
import json
import re
import io
import time

import boto3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. PAGE & ENVIRONMENT CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="Customer Intelligence AI Platform",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


def find_project_file(*subpaths):
    """Find a project file across modern structured subdirectories or legacy root."""
    for subpath in subpaths:
        target = BASE_DIR / subpath
        if target.exists():
            return target
    return BASE_DIR / subpaths[0]


TEST_FILE = find_project_file(
    Path("data/processed/test.csv"),
    Path("test.csv"),
)

EVALUATION_FILE = find_project_file(
    Path("data/evaluation/churn_evaluation_results.csv"),
    Path("churn_evaluation_results.csv"),
)

RAW_DATA_FILE = find_project_file(
    Path("data/raw/Telco-Customer-Churn.csv"),
    Path("Telco-Customer-Churn.csv"),
)

REGION = st.secrets.get("aws", {}).get("region", "ap-south-1")
BEDROCK_MODEL = st.secrets.get(
    "bedrock", {}
).get("model_id", "apac.amazon.nova-lite-v1:0")

SAGEMAKER_ENDPOINT = st.secrets.get(
    "sagemaker", {}
).get("endpoint_name", "customer-churn-endpoint")

LOCAL_MODEL_PATH = find_project_file(
    Path(st.secrets.get("explainability", {}).get("local_model_path", "models/xgboost_model.json")),
    Path("models/xgboost_model.json"),
    Path("xgboost_model.json"),
)

LOW_LIMIT = 0.30
HIGH_LIMIT = 0.60

REQUIRED_CUSTOMER_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


# ==============================================================================
# 2. CACHED CLIENTS & RESOURCE MANAGERS
# ==============================================================================

@st.cache_resource(show_spinner=False)
def get_sagemaker_client(region_name: str):
    """Obtain a cached boto3 SageMaker runtime client."""
    return boto3.client("sagemaker-runtime", region_name=region_name)


@st.cache_resource(show_spinner=False)
def get_bedrock_client(region_name: str):
    """Obtain a cached boto3 Bedrock runtime client."""
    return boto3.client("bedrock-runtime", region_name=region_name)


@st.cache_resource(show_spinner=False)
def load_local_xgboost_booster(model_path: str):
    """Load local XGBoost Booster for offline inference or SHAP explainability."""
    p = Path(model_path)
    if not p.exists():
        return None
    try:
        import xgboost as xgb
        model = xgb.Booster()
        model.load_model(str(p))
        return model
    except Exception:
        return None


# ==============================================================================
# 3. CSV HELPERS & DATA CACHING
# ==============================================================================

def normalize_column_names(columns):
    """Remove BOMs and strip surrounding whitespace without changing feature casing."""
    return [str(col).replace("\ufeff", "").strip() for col in columns]


@st.cache_data(show_spinner=False)
def read_csv_safely(source):
    """
    Read CSV file with robust BOM handling, delimiter detection, and column normalization.
    Supports file paths, strings, and uploaded file objects.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        content = path.read_bytes()
    else:
        content = source.getvalue()

    if not content or not content.strip():
        raise ValueError("The CSV file is empty.")

    last_error = None
    data = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            data = pd.read_csv(
                io.BytesIO(content),
                sep=None,
                engine="python",
                encoding=encoding,
                skipinitialspace=True,
            )
            break
        except (UnicodeDecodeError, pd.errors.ParserError) as err:
            last_error = err

    if data is None:
        raise ValueError(f"Could not read CSV file: {last_error}")

    if data.empty:
        raise ValueError("The CSV contains no data rows.")

    data.columns = normalize_column_names(data.columns)

    if data.columns.duplicated().any():
        dups = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found in CSV: {dups}")

    canonical = {col.casefold(): col for col in REQUIRED_CUSTOMER_COLUMNS}
    canonical.update({
        "customerid": "customerID",
        "customer_id": "customerID",
        "churnprobability": "Churn Probability",
        "churn_probability": "Churn Probability",
        "predictedchurn": "Predicted Churn",
        "risklevel": "Risk Level",
        "actualchurn": "Actual Churn",
        "actual_label": "Actual_Label",
    })

    rename_map = {}
    for col in data.columns:
        key = str(col).strip().casefold()
        if key in canonical:
            rename_map[col] = canonical[key]

    return data.rename(columns=rename_map)


def get_risk_level(probability: float) -> str:
    """Return categorical risk level from churn probability."""
    if probability < LOW_LIMIT:
        return "Low"
    if probability < HIGH_LIMIT:
        return "Medium"
    return "High"


@st.cache_data(show_spinner=False)
def get_feature_columns():
    """
    Return the exact model feature names and order from the reference test set.
    """
    if not TEST_FILE.exists():
        return None

    ref = read_csv_safely(TEST_FILE)
    columns = [
        col for col in ref.columns
        if col not in {
            "Churn", "customerID", "Customer ID", "CustomerID", "customer_id"
        }
    ]
    if not columns:
        raise ValueError("No model features were found in reference test.csv.")
    return columns


def match_feature_columns(frame: pd.DataFrame, feature_columns: list):
    """Match encoded model features against expected schema."""
    lookup = {}
    for col in frame.columns:
        key = str(col).strip().casefold()
        if key in lookup:
            raise ValueError(f"Ambiguous input column after case normalization: {col}")
        lookup[key] = col

    missing = [c for c in feature_columns if c.casefold() not in lookup]
    if missing:
        return None, missing

    source_cols = [lookup[c.casefold()] for c in feature_columns]
    features = frame[source_cols].copy()
    features.columns = feature_columns

    for col in features.columns:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    if features.isna().all(axis=None):
        raise ValueError("Model features contain no usable numeric values.")

    return features.fillna(0).astype(float), []


def prepare_customer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw Telco customer records or pre-encoded features into
    the exact 45-feature schema expected by the SageMaker XGBoost model.
    """
    feature_columns = get_feature_columns()
    if not feature_columns:
        raise FileNotFoundError(
            f"Reference schema not found at {TEST_FILE}. "
            "Ensure data/processed/test.csv is available."
        )

    frame = data.copy()
    frame.columns = normalize_column_names(frame.columns)

    frame = frame.drop(
        columns=[
            "Churn", "customerID", "CustomerID", "Customer ID", "customer_id",
            "Churn Probability", "Predicted Churn", "Risk Level",
            "Actual Churn", "Actual_Label",
        ],
        errors="ignore",
    )

    # 1. Try matching already encoded features
    encoded_features, _ = match_feature_columns(frame, feature_columns)
    if encoded_features is not None:
        return encoded_features

    # 2. Process raw Telco customer features
    lookup = {str(col).strip().casefold(): col for col in frame.columns}
    missing_original = [
        col for col in REQUIRED_CUSTOMER_COLUMNS if col.casefold() not in lookup
    ]

    if missing_original:
        visible = ", ".join(map(str, data.columns))
        raise ValueError(
            "CSV columns do not match the required schema.\n\n"
            f"Missing fields: {', '.join(missing_original)}\n\n"
            f"Detected fields: {visible}"
        )

    original = pd.DataFrame(index=frame.index)
    for col in REQUIRED_CUSTOMER_COLUMNS:
        original[col] = frame[lookup[col.casefold()]]

    for col in NUMERIC_COLUMNS:
        original[col] = pd.to_numeric(original[col], errors="coerce")

    for col in ["SeniorCitizen", "tenure", "MonthlyCharges"]:
        if original[col].isna().any():
            raise ValueError(f"Column '{col}' contains blank or invalid numeric values.")

    bad_total = original["TotalCharges"].isna()
    if bad_total.any():
        bad_tenure = original.loc[bad_total, "tenure"] != 0
        if bad_tenure.any():
            raise ValueError("TotalCharges contains invalid values for customers with tenure > 0.")
        original.loc[bad_total, "TotalCharges"] = 0

    for col in CATEGORICAL_COLUMNS:
        original[col] = original[col].astype("string").str.strip()

    if original[CATEGORICAL_COLUMNS].isna().any().any():
        raise ValueError("One or more categorical fields contain missing values.")

    encoded = pd.get_dummies(
        original[REQUIRED_CUSTOMER_COLUMNS],
        columns=CATEGORICAL_COLUMNS,
        dtype=int,
    )

    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    for col in encoded.columns:
        encoded[col] = pd.to_numeric(encoded[col], errors="coerce")

    return encoded.fillna(0).astype(float)


# ==============================================================================
# 4. SAGEMAKER & LOCAL INFERENCE ENGINE (FAST BATCHING)
# ==============================================================================

def predict_with_sagemaker_batched(
    features: pd.DataFrame,
    endpoint_name: str,
    region: str,
    batch_size: int = 250,
    progress_bar=None,
    status_container=None,
) -> tuple[list[float], float]:
    """
    Invoke SageMaker endpoint using fast multi-line batch CSV payloads.
    Achieves 200+ rows/second compared to ~15 rows/second in sequential calls.
    Returns (probabilities, elapsed_seconds).
    """
    runtime = get_sagemaker_client(region)
    total_rows = len(features)
    probabilities = []
    t_start = time.time()

    for start_idx in range(0, total_rows, batch_size):
        end_idx = min(start_idx + batch_size, total_rows)
        chunk = features.iloc[start_idx:end_idx]

        payload = chunk.to_csv(header=False, index=False).encode("utf-8")

        try:
            response = runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType="text/csv",
                Accept="text/csv",
                Body=payload,
            )
            body = response["Body"].read().decode("utf-8").strip()

            batch_numbers = []
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                extracted = re.findall(
                    r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", line
                )
                if extracted:
                    batch_numbers.append(float(extracted[0]))

            if len(batch_numbers) != len(chunk):
                # Fallback to general float extraction across body
                all_extracted = re.findall(
                    r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", body
                )
                batch_numbers = [float(x) for x in all_extracted]

            if len(batch_numbers) != len(chunk):
                raise ValueError(
                    f"Batch response count mismatch: expected {len(chunk)}, "
                    f"got {len(batch_numbers)}"
                )

            probabilities.extend(batch_numbers)

        except Exception:
            # Fallback for this chunk: row-by-row invocation
            for _, row in chunk.iterrows():
                row_payload = ",".join(
                    format(float(v), ".10g") for v in row.tolist()
                )
                resp = runtime.invoke_endpoint(
                    EndpointName=endpoint_name,
                    ContentType="text/csv",
                    Accept="text/csv",
                    Body=row_payload.encode("utf-8"),
                )
                b = resp["Body"].read().decode("utf-8").strip()
                nums = re.findall(
                    r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", b
                )
                probabilities.append(float(nums[0]) if nums else 0.5)

        if progress_bar:
            progress_bar.progress(min(1.0, end_idx / total_rows))
        if status_container:
            status_container.caption(
                f"Scored {end_idx:,} of {total_rows:,} records via SageMaker..."
            )

    elapsed = time.time() - t_start
    clipped = [min(max(float(p), 0.0), 1.0) for p in probabilities]
    return clipped, elapsed


def predict_with_local_xgboost(
    features: pd.DataFrame, model_path: Path
) -> tuple[list[float], float]:
    """Execute high-speed local inference using XGBoost Booster."""
    import xgboost as xgb
    model = load_local_xgboost_booster(str(model_path))
    if model is None:
        raise RuntimeError(f"Local XGBoost model could not be loaded from {model_path}")

    t_start = time.time()
    dmatrix = xgb.DMatrix(features)
    preds = model.predict(dmatrix)
    elapsed = time.time() - t_start
    return preds.tolist(), elapsed


def run_prediction_pipeline(
    features: pd.DataFrame,
    inference_mode: str = "SageMaker Cloud Endpoint",
    progress_bar=None,
    status_container=None,
) -> tuple[list[float], float, str]:
    """Execute prediction using either SageMaker or local Booster with automatic fallback."""
    if inference_mode == "SageMaker Cloud Endpoint" and SAGEMAKER_ENDPOINT:
        try:
            preds, elapsed = predict_with_sagemaker_batched(
                features,
                endpoint_name=SAGEMAKER_ENDPOINT,
                region=REGION,
                batch_size=250,
                progress_bar=progress_bar,
                status_container=status_container,
            )
            return preds, elapsed, f"SageMaker ({SAGEMAKER_ENDPOINT})"
        except Exception as err:
            if LOCAL_MODEL_PATH.exists():
                st.warning(
                    f"SageMaker endpoint invocation notice: {err}. "
                    "Automatically falling back to local XGBoost model."
                )
                preds, elapsed = predict_with_local_xgboost(features, LOCAL_MODEL_PATH)
                return preds, elapsed, "Local XGBoost (Fallback)"
            raise err

    # Local mode
    preds, elapsed = predict_with_local_xgboost(features, LOCAL_MODEL_PATH)
    return preds, elapsed, "Local XGBoost Booster"


def add_prediction_columns(data: pd.DataFrame, probabilities: list[float]) -> pd.DataFrame:
    """Attach structured prediction columns to customer dataframe."""
    result = data.copy()
    result["Churn Probability"] = probabilities
    result["Predicted Churn"] = np.where(
        result["Churn Probability"] >= 0.5, "Yes", "No"
    )
    result["Risk Level"] = result["Churn Probability"].apply(get_risk_level)
    return result


# ==============================================================================
# 5. SHAP EXPLAINABILITY & BEDROCK SYNTHESIS
# ==============================================================================

def get_shap_contributions(features: pd.DataFrame, row_index: int = 0, top_n: int = 6):
    """Compute local SHAP feature importance values for a single customer."""
    if not LOCAL_MODEL_PATH.exists():
        return None, None

    try:
        import shap
        model = load_local_xgboost_booster(str(LOCAL_MODEL_PATH))
        if model is None:
            return None, None

        row = features.iloc[[row_index]].astype(float)
        explainer = shap.TreeExplainer(model)
        values = np.asarray(explainer.shap_values(row))

        if values.ndim == 2:
            values = values[0]

        df_shap = pd.DataFrame({
            "Feature": row.columns,
            "Customer Value": row.iloc[0].values,
            "SHAP Contribution": values,
        })
        df_shap["Impact"] = df_shap["SHAP Contribution"].abs()
        top_shap = df_shap.sort_values("Impact", ascending=False).head(top_n).copy()
        top_shap["Direction"] = np.where(
            top_shap["SHAP Contribution"] > 0, "Increases Churn Risk", "Decreases Churn Risk"
        )
        return top_shap, explainer.expected_value
    except Exception:
        return None, None


def generate_bedrock_retention_plan(
    customer_profile: dict, probability: float, shap_items: list[str] = None
) -> str:
    """Generate structured executive retention plan via Amazon Bedrock (Nova Lite)."""
    risk = get_risk_level(probability)
    evidence = (
        "\n".join(f"- {item}" for item in shap_items)
        if shap_items
        else "No individual SHAP values available. Analyze based on profile metrics."
    )

    prompt = f"""
You are an executive customer retention strategist.
Analyze the following customer churn risk assessed by our AWS SageMaker XGBoost predictive model:

Model Output:
- Churn Probability: {probability:.1%}
- Risk Category: {risk}

Customer Account Profile:
{json.dumps(customer_profile, default=str, indent=2)}

Key Feature Impact (SHAP):
{evidence}

Produce a concise, high-impact retention assessment in markdown containing:
### 1. Risk Diagnosis
Briefly explain the primary factors driving this customer's risk profile.

### 2. High-Impact Retention Actions
Provide 3 concrete, realistic interventions (e.g. rate plan adjustments, contract upgrade incentives, support outreach).

### 3. Customer Care Representative Script
Provide a professional, empathetic 3-sentence outreach script tailored to this customer's services.
"""

    client = get_bedrock_client(REGION)
    response = client.converse(
        modelId=BEDROCK_MODEL,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 650, "temperature": 0.2},
    )
    return response["output"]["message"]["content"][0]["text"]


# ==============================================================================
# 6. APPLICATION SIDEBAR
# ==============================================================================

with st.sidebar:
    st.subheader("Customer Intelligence AI")
    st.caption("AWS SageMaker & Amazon Bedrock Retention Platform")
    st.divider()

    selected_view = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Individual Prediction",
            "Model Performance & Benchmark",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**Inference Engine**")
    inference_engine = st.selectbox(
        "Model Backend",
        ["SageMaker Cloud Endpoint", "Local XGBoost Booster"],
        index=0 if SAGEMAKER_ENDPOINT else 1,
        help="Select whether to score records using the live AWS SageMaker endpoint or the local XGBoost model.",
    )

    with st.expander("Cloud System Telemetry", expanded=False):
        st.markdown(f"**AWS Region:** `{REGION}`")
        st.markdown(f"**SageMaker:** `{SAGEMAKER_ENDPOINT or 'Not Configured'}`")
        st.markdown(f"**Bedrock Model:** `{BEDROCK_MODEL}`")
        st.markdown(f"**Local Model:** `{LOCAL_MODEL_PATH.name}`")

    st.divider()
    st.markdown("**Risk Segmentation Thresholds**")
    st.caption("Low Risk: < 30%")
    st.caption("Medium Risk: 30% – 59.9%")
    st.caption("High Risk: ≥ 60%")


# ==============================================================================
# VIEW 1: DASHBOARD OVERVIEW
# ==============================================================================

if selected_view == "Dashboard Overview":
    st.title("Customer Intelligence Dashboard")
    st.markdown(
        "Batch score customer cohorts, analyze retention exposure, and trigger "
        "automated Amazon Bedrock advisory workflows."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        help="Upload a CSV with original customer attributes (e.g., Telco dataset) or pre-encoded model features.",
    )

    if uploaded_file is None:
        st.info("Upload a customer CSV file above to display the dashboard and generate predictions.")
        st.stop()

    try:
        raw_input_df = read_csv_safely(uploaded_file)
        st.success(f"Uploaded CSV with {len(raw_input_df):,} customer records successfully loaded.")
    except Exception as e:
        st.error(f"Error parsing uploaded file: {e}")
        st.stop()

    # Session State Prediction Cache based on uploaded file
    cache_key = f"predictions_{uploaded_file.name}_{uploaded_file.size}_{inference_engine}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = None

    # If the uploaded CSV already has predictions, load them directly
    if "Churn Probability" in raw_input_df.columns and st.session_state[cache_key] is None:
        probs = pd.to_numeric(raw_input_df["Churn Probability"], errors="coerce").fillna(0).tolist()
        results = add_prediction_columns(raw_input_df, probs)
        if "Customer ID" not in results.columns:
            if "customerID" in raw_input_df.columns:
                results.insert(0, "Customer ID", raw_input_df["customerID"].astype(str))
            else:
                results.insert(0, "Customer ID", [f"CUST-{1000 + i}" for i in range(len(results))])

        feature_matrix = None
        try:
            feature_matrix = prepare_customer_features(raw_input_df)
        except Exception:
            pass

        st.session_state[cache_key] = {
            "results": results,
            "features": feature_matrix,
            "elapsed": 0.0,
            "backend": "Uploaded Predictions",
        }

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        trigger_scoring = st.button(
            "Run Predictive Scoring" if st.session_state[cache_key] is None else "Re-score Customers",
            type="primary",
            icon=":material/bolt:",
            use_container_width=True,
        )

    if trigger_scoring or st.session_state[cache_key] is not None:
        if trigger_scoring or st.session_state[cache_key] is None:
            try:
                p_bar = st.progress(0.0)
                status_txt = st.empty()
                feature_matrix = prepare_customer_features(raw_input_df)

                probs, elapsed, backend_used = run_prediction_pipeline(
                    feature_matrix,
                    inference_mode=inference_engine,
                    progress_bar=p_bar,
                    status_container=status_txt,
                )
                p_bar.empty()
                status_txt.empty()

                results = add_prediction_columns(raw_input_df, probs)

                if "Customer ID" not in results.columns:
                    if "customerID" in raw_input_df.columns:
                        results.insert(0, "Customer ID", raw_input_df["customerID"].astype(str))
                    else:
                        results.insert(
                            0, "Customer ID", [f"CUST-{1000 + i}" for i in range(len(results))]
                        )

                st.session_state[cache_key] = {
                    "results": results,
                    "features": feature_matrix,
                    "elapsed": elapsed,
                    "backend": backend_used,
                }
            except Exception as err:
                st.error(f"Prediction pipeline encountered an issue: {err}")
                st.stop()

        cached_data = st.session_state[cache_key]
        results = cached_data["results"]
        feature_matrix = cached_data["features"]
        elapsed = cached_data["elapsed"]
        backend = cached_data["backend"]

        # Telemetry Banner
        if elapsed > 0:
            st.success(
                f"Successfully scored {len(results):,} customers in {elapsed:.2f} seconds "
                f"({len(results)/max(elapsed, 0.001):.1f} customers/sec) via {backend}."
            )
        else:
            st.info(f"Displaying {len(results):,} pre-scored customer predictions.")

        # High-Level Executive KPI Row
        total_cust = len(results)
        churn_count = int((results["Churn Probability"] >= 0.5).sum())
        churn_rate = churn_count / total_cust
        high_risk_count = int((results["Risk Level"] == "High").sum())
        avg_prob = float(results["Churn Probability"].mean())

        # Financial exposure calculation
        if "MonthlyCharges" in results.columns:
            m_charges = pd.to_numeric(results["MonthlyCharges"], errors="coerce").fillna(0)
            monthly_at_risk = float(m_charges[results["Churn Probability"] >= 0.5].sum())
            annual_at_risk = monthly_at_risk * 12
        else:
            monthly_at_risk = churn_count * 70.0
            annual_at_risk = monthly_at_risk * 12

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Customers", f"{total_cust:,}")
        k2.metric("Predicted Churners", f"{churn_count:,}", f"{churn_rate:.1%} rate", delta_color="inverse")
        k3.metric("High-Risk Accounts", f"{high_risk_count:,}", f"{high_risk_count/total_cust:.1%}")
        k4.metric("Avg Churn Risk", f"{avg_prob:.1%}")
        k5.metric("Monthly Revenue at Risk", f"${monthly_at_risk:,.0f}", f"${annual_at_risk:,.0f}/yr", delta_color="inverse")

        st.divider()

        # Visual Analytics
        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("Risk Level Segmentation")
            risk_df = (
                results["Risk Level"]
                .value_counts()
                .reindex(["Low", "Medium", "High"], fill_value=0)
                .reset_index()
            )
            risk_df.columns = ["Risk Level", "Customers"]
            color_map = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}

            fig_donut = px.pie(
                risk_df,
                names="Risk Level",
                values="Customers",
                color="Risk Level",
                color_discrete_map=color_map,
                hole=0.55,
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent+label")
            fig_donut.update_layout(
                margin=dict(t=20, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with c_right:
            st.subheader("Probability Distribution & Cutoffs")
            fig_hist = px.histogram(
                results,
                x="Churn Probability",
                nbins=25,
                color="Risk Level",
                color_discrete_map=color_map,
            )
            fig_hist.add_vline(x=0.30, line_dash="dash", line_color="#10b981", annotation_text="Low Limit")
            fig_hist.add_vline(x=0.60, line_dash="dash", line_color="#ef4444", annotation_text="High Limit")
            fig_hist.update_xaxes(tickformat=".0%")
            fig_hist.update_layout(
                margin=dict(t=20, b=20, l=20, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # Customer Risk Explorer Table
        st.divider()
        st.subheader("Customer Risk Explorer")

        f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
        with f_col1:
            risk_filter = st.multiselect(
                "Filter by Risk Segment",
                ["Low", "Medium", "High"],
                default=["High", "Medium", "Low"],
            )
        with f_col2:
            sort_by = st.selectbox(
                "Sort Results",
                [
                    "Highest Churn Probability",
                    "Lowest Churn Probability",
                    "Highest Monthly Charges",
                ],
            )
        with f_col3:
            search_query = st.text_input("Search Customer ID", placeholder="Search by ID...")

        filtered = results[results["Risk Level"].isin(risk_filter)].copy()

        if search_query:
            filtered = filtered[
                filtered["Customer ID"].astype(str).str.contains(search_query, case=False)
            ]

        if sort_by == "Highest Churn Probability":
            filtered = filtered.sort_values("Churn Probability", ascending=False)
        elif sort_by == "Lowest Churn Probability":
            filtered = filtered.sort_values("Churn Probability", ascending=True)
        elif sort_by == "Highest Monthly Charges" and "MonthlyCharges" in filtered.columns:
            filtered = filtered.sort_values("MonthlyCharges", ascending=False)

        cols_to_show = [
            c for c in [
                "Customer ID", "Churn Probability", "Risk Level", "Predicted Churn",
                "tenure", "Contract", "MonthlyCharges", "TotalCharges", "InternetService", "TechSupport",
            ] if c in filtered.columns
        ]
        if not cols_to_show:
            cols_to_show = list(filtered.columns[:8])

        st.dataframe(
            filtered[cols_to_show].style.format({
                "Churn Probability": "{:.1%}",
                "MonthlyCharges": "${:.2f}",
                "TotalCharges": "${:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
            height=320,
        )

        st.download_button(
            "Download Scored Predictions (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="customer_churn_scored_cohort.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        # Single Customer Deep Dive & Retention Advisory
        st.divider()
        st.subheader("Customer AI Retention Advisory")
        st.markdown("Select a customer from the cohort to review model drivers and generate an Amazon Bedrock action plan.")

        if not filtered.empty:
            customer_ids = filtered["Customer ID"].tolist()
            selected_id = st.selectbox(
                "Select Customer Account",
                customer_ids,
                format_func=lambda cid: (
                    f"{cid} | "
                    f"Risk: {filtered[filtered['Customer ID'] == cid]['Risk Level'].values[0]} "
                    f"({filtered[filtered['Customer ID'] == cid]['Churn Probability'].values[0]:.1%})"
                ),
            )

            sel_cust_row = filtered[filtered["Customer ID"] == selected_id].iloc[0]
            sel_idx = filtered.index[filtered["Customer ID"] == selected_id][0]
            sel_prob = float(sel_cust_row["Churn Probability"])
            sel_risk = get_risk_level(sel_prob)

            d_col1, d_col2 = st.columns([1, 1])

            with d_col1:
                st.markdown(f"**Customer ID:** `{selected_id}`")
                st.markdown(f"**Assessed Churn Probability:** `{sel_prob:.1%}`")
                st.markdown(f"**Assigned Tier:** `{sel_risk} Risk`")

                # Clean profile dict
                profile_dict = sel_cust_row.drop(
                    labels=[
                        "Customer ID", "customerID", "Churn Probability",
                        "Predicted Churn", "Risk Level", "Actual Churn", "Actual_Label",
                    ],
                    errors="ignore",
                ).to_dict()

                st.json(profile_dict, expanded=False)

            with d_col2:
                # Local SHAP visualization
                row_pos = results.index.get_loc(sel_idx)
                if not isinstance(row_pos, (int, np.integer)):
                    row_pos = np.asarray(row_pos).flatten()[0]

                target_features = feature_matrix.iloc[[int(row_pos)]]
                shap_df, base_val = get_shap_contributions(target_features, row_index=0, top_n=6)

                if shap_df is not None:
                    st.markdown("**Top Feature Contributions (SHAP)**")
                    fig_shap = px.bar(
                        shap_df,
                        x="SHAP Contribution",
                        y="Feature",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Increases Churn Risk": "#ef4444",
                            "Decreases Churn Risk": "#10b981",
                        },
                    )
                    fig_shap.update_layout(
                        margin=dict(t=10, b=10, l=10, r=10),
                        yaxis=dict(autorange="reversed"),
                        height=250,
                        showlegend=False,
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)
                else:
                    st.info("SHAP explainability requires models/xgboost_model.json.")

            # Bedrock Synthesis Button
            if st.button("Generate Bedrock Retention Advisory", icon=":material/auto_awesome:"):
                with st.spinner("Generating personalized retention strategy with Amazon Nova Lite..."):
                    try:
                        shap_texts = (
                            [
                                f"{r['Feature']} ({r['Direction']}, SHAP {r['SHAP Contribution']:.3f})"
                                for _, r in shap_df.iterrows()
                            ]
                            if shap_df is not None
                            else None
                        )
                        advisory = generate_bedrock_retention_plan(
                            profile_dict, sel_prob, shap_items=shap_texts
                        )
                        st.markdown(advisory)
                    except Exception as b_err:
                        st.error(f"Bedrock synthesis error: {b_err}")


# ==============================================================================
# VIEW 2: INDIVIDUAL PREDICTION
# ==============================================================================

elif selected_view == "Individual Prediction":
    st.title("Individual Customer Prediction")
    st.markdown(
        "Evaluate real-time churn risk for a single customer profile with AWS SageMaker, "
        "inspect feature impact, and generate prescriptive retention scripts."
    )

    # Preset Profiles for Fast Demonstration
    col_pre1, col_pre2, _ = st.columns([1, 1, 3])
    with col_pre1:
        load_high = st.button("Load High-Risk Profile", icon=":material/warning:", use_container_width=True)
    with col_pre2:
        load_low = st.button("Load Low-Risk Profile", icon=":material/verified_user:", use_container_width=True)

    defaults = {
        "gender": "Female",
        "senior": 0,
        "partner": "No",
        "dependents": "No",
        "tenure": 3,
        "phone": "Yes",
        "multiple_lines": "No",
        "internet": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "contract": "Month-to-month",
        "paperless": "Yes",
        "payment": "Electronic check",
        "monthly": 95.50,
        "total": 286.50,
    }

    if load_low:
        defaults.update({
            "gender": "Male",
            "senior": 0,
            "partner": "Yes",
            "dependents": "Yes",
            "tenure": 54,
            "phone": "Yes",
            "multiple_lines": "Yes",
            "internet": "DSL",
            "online_security": "Yes",
            "online_backup": "Yes",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "contract": "Two year",
            "paperless": "No",
            "payment": "Credit card (automatic)",
            "monthly": 52.00,
            "total": 2808.00,
        })

    with st.form("single_customer_form"):
        st.subheader("Customer Account Parameters")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            in_gender = st.selectbox("Gender", ["Female", "Male"], index=0 if defaults["gender"] == "Female" else 1)
            in_senior = st.selectbox("Senior Citizen", [0, 1], index=defaults["senior"])
            in_partner = st.selectbox("Partner", ["Yes", "No"], index=0 if defaults["partner"] == "Yes" else 1)
            in_dependents = st.selectbox("Dependents", ["Yes", "No"], index=0 if defaults["dependents"] == "Yes" else 1)
            in_tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=int(defaults["tenure"]))

        with c2:
            st.markdown("**Services Subscribed**")
            in_phone = st.selectbox("Phone Service", ["Yes", "No"], index=0 if defaults["phone"] == "Yes" else 1)
            in_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], index=["No", "Yes", "No phone service"].index(defaults["multiple_lines"]))
            in_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(defaults["internet"]))
            in_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["online_security"]))
            in_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["online_backup"]))
            in_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["device_protection"]))

        with c3:
            st.markdown("**Contract & Billing**")
            in_tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["tech_support"]))
            in_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["streaming_tv"]))
            in_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(defaults["streaming_movies"]))
            in_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(defaults["contract"]))
            in_paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if defaults["paperless"] == "Yes" else 1)
            in_payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=[
                    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
                ].index(defaults["payment"]),
            )
            in_monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=float(defaults["monthly"]))
            in_total = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=float(defaults["total"]))

        submit_btn = st.form_submit_button(
            "Score Customer Churn Risk",
            type="primary",
            icon=":material/bolt:",
            use_container_width=True,
        )

    if submit_btn:
        customer_record = pd.DataFrame([{
            "gender": in_gender,
            "SeniorCitizen": in_senior,
            "Partner": in_partner,
            "Dependents": in_dependents,
            "tenure": in_tenure,
            "PhoneService": in_phone,
            "MultipleLines": in_lines,
            "InternetService": in_internet,
            "OnlineSecurity": in_security,
            "OnlineBackup": in_backup,
            "DeviceProtection": in_protection,
            "TechSupport": in_tech,
            "StreamingTV": in_tv,
            "StreamingMovies": in_movies,
            "Contract": in_contract,
            "PaperlessBilling": in_paperless,
            "PaymentMethod": in_payment,
            "MonthlyCharges": in_monthly,
            "TotalCharges": in_total,
        }])

        try:
            with st.spinner("Invoking model inference pipeline..."):
                encoded_row = prepare_customer_features(customer_record)
                probs, latency, backend_used = run_prediction_pipeline(
                    encoded_row, inference_mode=inference_engine
                )
                pred_prob = probs[0]
                pred_risk = get_risk_level(pred_prob)

            st.divider()
            st.subheader("Model Prediction Output")

            # Output Presentation: Modern Risk Gauge & KPI Cards
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                gauge_color = "#ef4444" if pred_risk == "High" else ("#f59e0b" if pred_risk == "Medium" else "#10b981")
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=pred_prob * 100,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": f"Churn Probability ({pred_risk} Risk)", "font": {"size": 20}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {"range": [0, 30], "color": "#dcfce7"},
                            {"range": [30, 60], "color": "#fef3c7"},
                            {"range": [60, 100], "color": "#fee2e2"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": pred_prob * 100,
                        },
                    },
                ))
                fig_gauge.update_layout(height=260, margin=dict(t=30, b=10, l=30, r=30))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with res_col2:
                m_1, m_2 = st.columns(2)
                m_1.metric("Predicted Verdict", "Churn" if pred_prob >= 0.5 else "Retain")
                m_2.metric("Inference Engine", backend_used)

                annual_rev = in_monthly * 12
                m_3, m_4 = st.columns(2)
                m_3.metric("Annual Revenue at Risk", f"${annual_rev:,.2f}")
                m_4.metric("Inference Latency", f"{latency * 1000:.0f} ms")

                if pred_risk == "High":
                    st.error("Immediate retention intervention recommended for this account.")
                elif pred_risk == "Medium":
                    st.warning("Customer exhibiting churn signals. Proactive engagement advised.")
                else:
                    st.success("Customer shows strong retention signals and low churn probability.")

            # Top SHAP Feature Contributions for this Customer
            st.divider()
            st.subheader("Explainability & Risk Factor Analysis")
            shap_df, _ = get_shap_contributions(encoded_row, row_index=0, top_n=6)

            sh_col1, sh_col2 = st.columns([1, 1])
            with sh_col1:
                if shap_df is not None:
                    fig_shap = px.bar(
                        shap_df,
                        x="SHAP Contribution",
                        y="Feature",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Increases Churn Risk": "#ef4444",
                            "Decreases Churn Risk": "#10b981",
                        },
                    )
                    fig_shap.update_layout(
                        margin=dict(t=10, b=10, l=10, r=10),
                        yaxis=dict(autorange="reversed"),
                        height=260,
                        showlegend=False,
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)
                else:
                    st.info("SHAP breakdown requires models/xgboost_model.json.")

            with sh_col2:
                st.markdown("**Prescriptive Retention Checklist**")
                if in_contract == "Month-to-month":
                    st.markdown("- **Offer Long-Term Contract Incentive**: Transition from Month-to-Month to 1-Year agreement with a 10% credit.")
                if in_tech == "No":
                    st.markdown("- **Complimentary Tech Support**: Provide 3 months of free dedicated tech assistance.")
                if in_payment == "Electronic check":
                    st.markdown("- **Auto-Pay Enrollment Bonus**: Encourage bank transfer or credit card auto-pay with a one-time bill credit.")
                if in_tenure < 12:
                    st.markdown("- **Onboarding Outreach**: Schedule a proactive check-in call with customer success.")

            # Bedrock AI Advisory
            st.divider()
            st.subheader("Amazon Bedrock Retention Advisory (Nova Lite)")
            with st.spinner("Synthesizing strategic recommendations via Amazon Nova Lite..."):
                try:
                    shap_items = (
                        [
                            f"{r['Feature']} ({r['Direction']}, SHAP {r['SHAP Contribution']:.3f})"
                            for _, r in shap_df.iterrows()
                        ]
                        if shap_df is not None
                        else None
                    )
                    advisory_text = generate_bedrock_retention_plan(
                        customer_record.iloc[0].to_dict(), pred_prob, shap_items=shap_items
                    )
                    st.markdown(advisory_text)
                except Exception as b_err:
                    st.error(f"Bedrock advisory synthesis failed: {b_err}")

        except Exception as err:
            st.error(f"Prediction failed: {err}")


# ==============================================================================
# VIEW 3: MODEL PERFORMANCE & BENCHMARK
# ==============================================================================

else:
    st.title("Model Performance & Evaluation Benchmark")
    st.markdown(
        "Historical ground truth verification and diagnostic metrics for the deployed "
        "AWS SageMaker XGBoost model across held-out test data."
    )

    if EVALUATION_FILE.exists():
        eval_df = read_csv_safely(EVALUATION_FILE)

        # Flexible column resolution for ground truth, predictions, and probabilities
        act_col = next((c for c in ["Actual_Churn", "Actual Churn", "Actual_Label", "Churn"] if c in eval_df.columns), None)
        pred_col = next((c for c in ["Predicted_Churn", "Predicted Churn", "Predicted_Label"] if c in eval_df.columns), None)
        prob_col = next((c for c in ["Churn Probability", "Churn_Probability", "Probability"] if c in eval_df.columns), None)

        if act_col is None or pred_col is None:
            st.error(f"Evaluation dataset must contain actual and predicted churn columns. Found: {list(eval_df.columns)}")
            st.stop()

        label_map = {"No": 0, "Yes": 1, "0": 0, "1": 1, 0: 0, 1: 1}
        actual = eval_df[act_col].map(label_map).fillna(0).astype(int).to_numpy()
        pred = eval_df[pred_col].map(label_map).fillna(0).astype(int).to_numpy()

        if prob_col and prob_col in eval_df.columns:
            prob = pd.to_numeric(eval_df[prob_col], errors="coerce").fillna(0).to_numpy()
        else:
            prob = None

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, roc_auc_score,
        )

        acc = accuracy_score(actual, pred)
        prec = precision_score(actual, pred, zero_division=0)
        rec = recall_score(actual, pred, zero_division=0)
        f1 = f1_score(actual, pred, zero_division=0)
        auc = roc_auc_score(actual, prob) if prob is not None and len(np.unique(actual)) > 1 else 0.0
        cm = confusion_matrix(actual, pred, labels=[0, 1])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test Accuracy", f"{acc * 100:.2f}%")
        m2.metric("ROC-AUC Score", f"{auc:.4f}")
        m3.metric("Precision", f"{prec:.4f}")
        m4.metric("Recall", f"{rec:.4f}")
        m5.metric("F1 Score", f"{f1:.4f}")

        st.divider()
        b_col1, b_col2 = st.columns(2)

        with b_col1:
            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: No Churn", "Actual: Churn"],
                columns=["Pred: No Churn", "Pred: Churn"],
            )
            fig_cm = px.imshow(
                cm_df,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_cm.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=320)
            st.plotly_chart(fig_cm, use_container_width=True)

        with b_col2:
            st.subheader("Evaluation Data Table")
            st.dataframe(eval_df.head(20), use_container_width=True, height=320)

    else:
        st.info(
            f"Evaluation results file not found at {EVALUATION_FILE}. "
            "Run scripts/05_evaluate_model.py to generate benchmarks."
        )

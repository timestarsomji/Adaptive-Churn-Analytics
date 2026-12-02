
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Adaptive Churn Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1 {
    color: #F1F5F9;
    font-weight: 800;
}

h2, h3 {
    color: #E2E8F0;
    font-weight: 700;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1 {
    color: #14B8A6;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

[data-testid="stMetricValue"] {
    color: #14B8A6;
    font-weight: 800;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #0D9488;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1rem;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #14B8A6;
    color: white;
    border: none;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
    overflow: hidden;
}

hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
CHART_DIR = REPORT_DIR / "charts"

ENGINEERED_FILE = DATASET_DIR / "engineered_telco_churn.csv"
RISK_FILE = DATASET_DIR / "customer_risk_scores.csv"
SEGMENT_FILE = DATASET_DIR / "segmented_telco_churn.csv"
MODEL_FILE = MODEL_DIR / "best_churn_model.joblib"

SHAP_IMPORTANCE_FILE = REPORT_DIR / "shap_feature_importance.csv"
INDIVIDUAL_SHAP_FILE = REPORT_DIR / "individual_customer_shap.csv"


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def find_column(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name

    lower_columns = {str(c).lower(): c for c in df.columns}

    for name in possible_names:
        if name.lower() in lower_columns:
            return lower_columns[name.lower()]

    return None


def show_missing_file(path):
    st.error(f"Required file not found: {path}")
    st.info("Check that the earlier project stages have been completed and the file exists.")
    st.stop()


def clean_churn_values(series):
    return series.astype(str).str.strip().str.lower().map({
        "yes": "Yes",
        "no": "No",
        "1": "Yes",
        "0": "No",
        "true": "Yes",
        "false": "No"
    })


# Load main project files
for file_path in [ENGINEERED_FILE, RISK_FILE, SEGMENT_FILE, MODEL_FILE]:
    if not file_path.exists():
        show_missing_file(file_path)

try:
    customers = load_csv(ENGINEERED_FILE)
    risk_data = load_csv(RISK_FILE)
    segments = load_csv(SEGMENT_FILE)
    model = load_model(MODEL_FILE)
except Exception as error:
    st.error(f"Error loading project files: {error}")
    st.stop()


# Identify important columns
customer_id_col = find_column(customers, ["customerID", "CustomerID", "customer_id"])
churn_col = find_column(customers, ["Churn", "churn"])

risk_id_col = find_column(risk_data, ["customerID", "CustomerID", "customer_id"])
probability_col = find_column(
    risk_data,
    ["ChurnProbability", "churn_probability", "PredictedProbability",
     "predicted_probability", "Churn_Probability", "Probability"]
)
risk_category_col = find_column(
    risk_data,
    ["RiskCategory", "risk_category", "Risk_Level", "risk_level"]
)

segment_id_col = find_column(segments, ["customerID", "CustomerID", "customer_id"])
segment_col = find_column(
    segments,
    ["Segment", "segment", "Cluster", "cluster", "CustomerSegment", "customer_segment"]
)

if churn_col is None:
    st.error("The Churn column was not found in the engineered dataset.")
    st.stop()

if customer_id_col is None:
    st.error("The customer ID column was not found in the engineered dataset.")
    st.stop()

if probability_col is None:
    st.error("Could not identify the churn probability column in customer_risk_scores.csv.")
    st.write("Available columns:", list(risk_data.columns))
    st.stop()

if risk_category_col is None:
    st.error("Could not identify the risk category column in customer_risk_scores.csv.")
    st.write("Available columns:", list(risk_data.columns))
    st.stop()


# Prepare customer and risk data
customers[churn_col] = clean_churn_values(customers[churn_col])

risk_data[probability_col] = pd.to_numeric(
    risk_data[probability_col], errors="coerce"
)

if risk_data[probability_col].dropna().max() <= 1:
    risk_data["ProbabilityPercent"] = risk_data[probability_col] * 100
else:
    risk_data["ProbabilityPercent"] = risk_data[probability_col]

risk_data["RiskCategoryDisplay"] = (
    risk_data[risk_category_col].astype(str).str.strip().str.title()
)

risk_data["RiskCategoryDisplay"] = risk_data["RiskCategoryDisplay"].replace({
    "Low Risk": "Low",
    "Medium Risk": "Medium",
    "High Risk": "High"
})

# Join risk scores with customer details
if risk_id_col is not None:
    dashboard_data = customers.merge(
        risk_data[
            [risk_id_col, "ProbabilityPercent", "RiskCategoryDisplay"]
        ],
        left_on=customer_id_col,
        right_on=risk_id_col,
        how="left"
    )
else:
    dashboard_data = customers.copy()
    dashboard_data["ProbabilityPercent"] = np.nan
    dashboard_data["RiskCategoryDisplay"] = "Unknown"

# Join segmentation information
if segment_col is not None and segment_id_col is not None:
    segment_columns = [segment_id_col, segment_col]
    dashboard_data = dashboard_data.merge(
        segments[segment_columns],
        left_on=customer_id_col,
        right_on=segment_id_col,
        how="left",
        suffixes=("", "_segment")
    )


# Sidebar
st.sidebar.title("📊 Adaptive Churn Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Overview",
        "Customer Analytics",
        "Model Evaluation",
        "Downloadable Reports",
        "Churn Prediction",
        "New Customer Prediction",
        "Risk Scoring",
        "Explainable AI",
        "Customer Segmentation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Major Project | Customer Churn Prediction")
st.sidebar.caption("Machine Learning + Explainable AI")


# Helper functions
def metric_card(title, value, help_text=None):
    st.metric(title, value, help=help_text)


def get_numeric_column(df, column):
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def find_customer_row(customer_id):
    matched = customers[
        customers[customer_id_col].astype(str) == str(customer_id)
    ]

    if matched.empty:
        return None

    return matched.iloc[[0]]


def make_prediction(customer_row):
    X = customer_row.drop(
        columns=[customer_id_col, churn_col],
        errors="ignore"
    )

    probability = model.predict_proba(X)[0][1]
    prediction = model.predict(X)[0]

    return probability, prediction


# ---------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------

if page == "Overview":

    # Page heading
    st.title("📊 Adaptive Churn Analytics")
    st.markdown(
        "### Customer Intelligence & Predictive Analytics Platform"
    )
    st.caption(
        "Monitor customer behaviour, identify churn risks, "
        "and understand machine learning predictions."
    )

    st.markdown("---")

    # Calculate business KPIs
    total_customers = len(customers)
    churn_count = (customers[churn_col] == "Yes").sum()
    retained_count = total_customers - churn_count

    churn_rate = (
        churn_count / total_customers * 100
        if total_customers > 0 else 0
    )

    retention_rate = (
        retained_count / total_customers * 100
        if total_customers > 0 else 0
    )

    risk_counts = (
        dashboard_data["RiskCategoryDisplay"]
        .value_counts()
    )

    high_risk_count = risk_counts.get("High", 0)
    medium_risk_count = risk_counts.get("Medium", 0)
    low_risk_count = risk_counts.get("Low", 0)

    # KPI section
    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Customers",
            f"{total_customers:,}",
            "Total customers in the dataset"
        )

    with col2:
        metric_card(
            "Churned Customers",
            f"{churn_count:,}",
            "Customers who discontinued the service"
        )

    with col3:
        metric_card(
            "Churn Rate",
            f"{churn_rate:.2f}%",
            "Percentage of customers who churned"
        )

    with col4:
        metric_card(
            "High-Risk Customers",
            f"{high_risk_count:,}",
            "Customers classified in the high-risk category"
        )

    st.markdown("---")

    # Retention and risk overview
    st.subheader("Customer Retention & Risk")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Customer Retention")

        retention_fig = go.Figure(
            go.Pie(
                labels=["Retained", "Churned"],
                values=[retained_count, churn_count],
                hole=0.65,
                marker=dict(
                    colors=["#14B8A6", "#F43F5E"]
                ),
                textinfo="label+percent"
            )
        )

        retention_fig.update_layout(
            template="plotly_dark",
            showlegend=True,
            height=370,
            margin=dict(t=30, b=20, l=20, r=20),
            annotations=[
                dict(
                    text=f"{retention_rate:.1f}%",
                    x=0.5,
                    y=0.5,
                    font_size=25,
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            retention_fig,
            width="stretch"
        )

    with col2:
        st.markdown("#### Customer Risk Distribution")

        risk_distribution = pd.DataFrame({
            "Risk Category": ["Low", "Medium", "High"],
            "Customers": [
                low_risk_count,
                medium_risk_count,
                high_risk_count
            ]
        })

        risk_fig = px.bar(
            risk_distribution,
            x="Risk Category",
            y="Customers",
            color="Risk Category",
            color_discrete_map={
                "Low": "#14B8A6",
                "Medium": "#F59E0B",
                "High": "#F43F5E"
            },
            text="Customers",
            title="Customers by Predicted Risk"
        )

        risk_fig.update_layout(
            template="plotly_dark",
            height=370,
            showlegend=False,
            xaxis_title="Risk Category",
            yaxis_title="Number of Customers",
            margin=dict(t=50, b=30, l=20, r=20)
        )

        st.plotly_chart(
            risk_fig,
            width="stretch"
        )

    st.markdown("---")

    # Business insights
    st.subheader("Key Business Insights")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🟢 Low Risk")
        st.metric(
            "Customers",
            f"{low_risk_count:,}"
        )
        st.caption(
            "Customers with relatively low predicted churn risk."
        )

    with col2:
        st.markdown("#### 🟡 Medium Risk")
        st.metric(
            "Customers",
            f"{medium_risk_count:,}"
        )
        st.caption(
            "Customers who may benefit from retention campaigns."
        )

    with col3:
        st.markdown("#### 🔴 High Risk")
        st.metric(
            "Customers",
            f"{high_risk_count:,}"
        )
        st.caption(
            "Customers who may require priority retention attention."
        )

    st.markdown("---")

    # Project capabilities
    st.subheader("Platform Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **🤖 Predictive Analytics**
        - Machine learning-based churn prediction
        - Six-model performance comparison
        - New customer churn prediction

        **⚠️ Customer Risk Management**
        - Adaptive customer risk scoring
        - Low, medium and high-risk categories
        - Customer retention insights
        """)

    with col2:
        st.markdown("""
        **🧠 Explainable Artificial Intelligence**
        - SHAP-based global feature importance
        - Individual customer explanations

        **👥 Customer Intelligence**
        - Customer segmentation using clustering
        - Interactive customer analytics
        - Downloadable analytical reports
        """)

    st.markdown("---")

    st.caption(
        "Adaptive Churn Analytics | Machine Learning + "
        "Explainable AI | Major Project"
    )


# ---------------------------------------------------------
# 2. CUSTOMER ANALYTICS
# ---------------------------------------------------------

elif page == "Customer Analytics":

    st.title("📈 Customer Analytics")
    st.markdown("### Understand Customer Behaviour & Churn Patterns")
    st.caption(
        "Explore how contracts, customer tenure, service types "
        "and monthly charges influence customer churn."
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # CUSTOMER OVERVIEW METRICS
    # ---------------------------------------------------------

    st.subheader("Customer Behaviour Overview")

    total_customers = len(customers)
    churned_customers = (customers[churn_col] == "Yes").sum()
    customer_churn_rate = (
        churned_customers / total_customers * 100
        if total_customers > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", f"{total_customers:,}")

    with col2:
        st.metric("Churned Customers", f"{churned_customers:,}")

    with col3:
        st.metric("Customer Churn Rate", f"{customer_churn_rate:.2f}%")

    with col4:
        if "tenure" in customers.columns:
            avg_tenure = customers["tenure"].mean()
            st.metric("Average Tenure", f"{avg_tenure:.1f} Months")
        else:
            st.metric("Average Tenure", "N/A")

    st.markdown("---")

    # ---------------------------------------------------------
    # CONTRACT AND TENURE ANALYSIS
    # ---------------------------------------------------------

    st.subheader("Contract & Tenure Analysis")

    col1, col2 = st.columns(2)

    if "Contract" in customers.columns:

        with col1:
            contract_data = (
                customers.groupby("Contract")[churn_col]
                .apply(lambda x: (x == "Yes").mean() * 100)
                .reset_index(name="Churn Rate")
            )

            fig = px.bar(
                contract_data,
                x="Contract",
                y="Churn Rate",
                color="Contract",
                text_auto=".2f",
                title="Churn Rate by Contract Type",
                color_discrete_sequence=[
                    "#14B8A6", "#3B82F6", "#F59E0B"
                ]
            )

            fig.update_layout(
                template="plotly_dark",
                height=380,
                showlegend=False,
                xaxis_title="Contract Type",
                yaxis_title="Churn Rate (%)",
                margin=dict(t=60, b=30, l=20, r=20)
            )

            st.plotly_chart(fig, width="stretch")

    if "tenure" in customers.columns:

        with col2:
            tenure_data = customers.copy()

            tenure_data["Tenure Group"] = pd.cut(
                tenure_data["tenure"],
                bins=[-1, 12, 24, 48, 60, 72],
                labels=["0-12", "13-24", "25-48", "49-60", "61-72"]
            )

            tenure_churn = (
                tenure_data.groupby(
                    "Tenure Group", observed=False
                )[churn_col]
                .apply(lambda x: (x == "Yes").mean() * 100)
                .reset_index(name="Churn Rate")
            )

            fig = px.bar(
                tenure_churn,
                x="Tenure Group",
                y="Churn Rate",
                text_auto=".2f",
                title="Churn Rate by Customer Tenure",
                color="Churn Rate",
                color_continuous_scale=["#14B8A6", "#F59E0B", "#F43F5E"]
            )

            fig.update_layout(
                template="plotly_dark",
                height=380,
                showlegend=False,
                xaxis_title="Customer Tenure (Months)",
                yaxis_title="Churn Rate (%)",
                coloraxis_showscale=False,
                margin=dict(t=60, b=30, l=20, r=20)
            )

            st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # ---------------------------------------------------------
    # CHARGES AND INTERNET SERVICE ANALYSIS
    # ---------------------------------------------------------

    st.subheader("Service & Revenue Analysis")

    col1, col2 = st.columns(2)

    if "MonthlyCharges" in customers.columns:

        with col1:
            fig = px.box(
                customers,
                x=churn_col,
                y="MonthlyCharges",
                color=churn_col,
                title="Monthly Charges vs Churn",
                color_discrete_map={
                    "No": "#14B8A6",
                    "Yes": "#F43F5E"
                },
                labels={
                    churn_col: "Churn Status",
                    "MonthlyCharges": "Monthly Charges"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                height=380,
                margin=dict(t=60, b=30, l=20, r=20),
                showlegend=False
            )

            st.plotly_chart(fig, width="stretch")

    if "InternetService" in customers.columns:

        with col2:
            internet_data = (
                customers.groupby("InternetService")[churn_col]
                .apply(lambda x: (x == "Yes").mean() * 100)
                .reset_index(name="Churn Rate")
            )

            fig = px.bar(
                internet_data,
                x="InternetService",
                y="Churn Rate",
                color="InternetService",
                text_auto=".2f",
                title="Churn Rate by Internet Service",
                color_discrete_sequence=[
                    "#14B8A6", "#3B82F6", "#F59E0B"
                ]
            )

            fig.update_layout(
                template="plotly_dark",
                height=380,
                showlegend=False,
                xaxis_title="Internet Service",
                yaxis_title="Churn Rate (%)",
                margin=dict(t=60, b=30, l=20, r=20)
            )

            st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # ---------------------------------------------------------
    # CUSTOMER DATASET PREVIEW
    # ---------------------------------------------------------

    st.subheader("Customer Dataset Explorer")

    st.write(
        "Preview the customer records used for churn analysis."
    )

    st.dataframe(
        customers.head(100),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Showing the first 100 customer records from the dataset."
    )



# ---------------------------------------------------------
# 3. CHURN PREDICTION
# ---------------------------------------------------------


elif page == "Churn Prediction":

    st.title("🔮 Customer Churn Prediction")
    st.markdown("### AI-Powered Customer Risk Assessment")
    st.caption(
        "Predict the likelihood of an existing customer leaving "
        "the service using the trained XGBoost model."
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # CUSTOMER SELECTION
    # ---------------------------------------------------------

    st.subheader("Select Customer")

    col1, col2 = st.columns([3, 1])

    customer_ids = customers[customer_id_col].astype(str).tolist()

    with col1:
        selected_customer = st.selectbox(
            "Choose Customer ID",
            customer_ids
        )

    with col2:
        st.write("")
        st.write("")
        st.caption(f"Total customers: {len(customer_ids):,}")

    st.markdown("---")

    # ---------------------------------------------------------
    # RUN PREDICTION
    # ---------------------------------------------------------

    if st.button(
        "🔍 Predict Customer Churn",
        type="primary",
        width="stretch"
    ):

        customer_row = find_customer_row(selected_customer)

        if customer_row is None:
            st.error("Customer not found.")

        else:
            try:
                probability, prediction = make_prediction(customer_row)

                risk = (
                    "High" if probability >= 0.60
                    else "Medium" if probability >= 0.30
                    else "Low"
                )

                st.subheader("Prediction Results")

                # Main probability display
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown("#### Churn Probability")

                    st.markdown(
                        f"<h1 style='color:#14B8A6;"
                        f"font-size:48px;'>{probability * 100:.2f}%"
                        f"</h1>",
                        unsafe_allow_html=True
                    )

                    st.progress(
                        max(0.0, min(1.0, float(probability)))
                    )

                    st.caption(
                        "Estimated probability of customer churn "
                        "according to the trained model."
                    )

                with col2:
                    st.markdown("#### Risk Category")

                    if risk == "High":
                        st.error("🔴 HIGH RISK")
                    elif risk == "Medium":
                        st.warning("🟡 MEDIUM RISK")
                    else:
                        st.success("🟢 LOW RISK")

                    st.markdown("#### Model Prediction")

                    if int(prediction) == 1:
                        st.error("Will Churn")
                    else:
                        st.success("Will Not Churn")

                st.markdown("---")

                # Prediction interpretation
                st.subheader("Prediction Interpretation")

                if risk == "High":
                    st.error(
                        "This customer has a high predicted churn risk. "
                        "Priority retention attention may be appropriate."
                    )

                elif risk == "Medium":
                    st.warning(
                        "This customer has a medium predicted churn risk. "
                        "Consider monitoring engagement and offering "
                        "appropriate retention incentives."
                    )

                else:
                    st.success(
                        "This customer has a low predicted churn risk. "
                        "Continue regular customer engagement."
                    )

                st.markdown("---")

                # Customer details
                st.subheader("Customer Information")

                customer_details = customer_row.drop(
                    columns=[churn_col], errors="ignore"
                ).T.reset_index()

                customer_details.columns = ["Feature", "Value"]
                customer_details["Value"] = (
                    customer_details["Value"].astype(str)
                )

                st.dataframe(
                    customer_details,
                    width="stretch",
                    hide_index=True
                )

                st.markdown("---")

                # Historical churn status
                actual = customer_row[churn_col].iloc[0]

                st.subheader("Historical Customer Status")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Actual Historical Churn Status",
                        str(actual)
                    )

                with col2:
                    st.metric(
                        "Model Prediction",
                        "Churn" if int(prediction) == 1 else "No Churn"
                    )

                st.caption(
                    "Historical status represents the actual label "
                    "in the dataset. It is shown for comparison and "
                    "is not an input to the prediction."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    else:
        st.info(
            "Select a customer ID and click **Predict Customer Churn** "
            "to generate an AI-based prediction."
        )



# ---------------------------------------------------------
# 4. RISK SCORING
# ---------------------------------------------------------

elif page == "Risk Scoring":

    st.title("⚠️ Adaptive Customer Risk Scoring")
    st.markdown("### Identify customers who are most likely to churn")
    st.caption(
        "Analyze predicted churn probabilities, identify high-risk "
        "customers, and prioritize retention activities."
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # PREPARE RISK DATA
    # ---------------------------------------------------------

    risk_order = ["Low", "Medium", "High"]

    risk_data_display = dashboard_data.copy()

    risk_data_display["ProbabilityPercent"] = pd.to_numeric(
        risk_data_display["ProbabilityPercent"],
        errors="coerce"
    )

    risk_counts = (
        risk_data_display["RiskCategoryDisplay"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
    )

    total_customers = len(risk_data_display)

    high_risk_count = int(risk_counts["High"])
    medium_risk_count = int(risk_counts["Medium"])
    low_risk_count = int(risk_counts["Low"])

    high_risk_percentage = (
        high_risk_count / total_customers * 100
        if total_customers > 0 else 0
    )

    average_probability = (
        risk_data_display["ProbabilityPercent"].mean()
    )

    # ---------------------------------------------------------
    # RISK OVERVIEW METRICS
    # ---------------------------------------------------------

    st.subheader("1. Customer Risk Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col2:
        st.metric(
            "High Risk Customers",
            f"{high_risk_count:,}",
            f"{high_risk_percentage:.1f}% of customers"
        )

    with col3:
        st.metric(
            "Medium Risk Customers",
            f"{medium_risk_count:,}"
        )

    with col4:
        st.metric(
            "Average Churn Probability",
            f"{average_probability:.2f}%"
            if pd.notna(average_probability) else "N/A"
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # RISK DISTRIBUTION
    # ---------------------------------------------------------

    st.subheader("2. Risk Category Distribution")

    risk_distribution = risk_counts.reset_index()
    risk_distribution.columns = ["Risk Category", "Customers"]

    risk_distribution["Percentage"] = (
        risk_distribution["Customers"]
        / total_customers * 100
        if total_customers > 0 else 0
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            risk_distribution,
            names="Risk Category",
            values="Customers",
            hole=0.55,
            title="Customer Distribution by Risk",
            color="Risk Category",
            color_discrete_map={
                "Low": "#14B8A6",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            legend_title_text="Risk Category"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        fig = px.bar(
            risk_distribution,
            x="Risk Category",
            y="Customers",
            text="Customers",
            color="Risk Category",
            color_discrete_map={
                "Low": "#14B8A6",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            },
            title="Number of Customers in Each Risk Category"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            xaxis_title="Risk Category",
            yaxis_title="Number of Customers"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.dataframe(
        risk_distribution.style.format({
            "Percentage": "{:.2f}%"
        }),
        hide_index=True,
        width="stretch"
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # AVERAGE RISK PROBABILITY
    # ---------------------------------------------------------

    st.subheader("3. Average Churn Probability by Risk Category")

    average_risk = (
        risk_data_display
        .groupby("RiskCategoryDisplay")["ProbabilityPercent"]
        .mean()
        .reindex(risk_order)
        .dropna()
        .reset_index()
    )

    average_risk.columns = [
        "Risk Category",
        "Average Churn Probability"
    ]

    if not average_risk.empty:

        fig = px.bar(
            average_risk,
            x="Risk Category",
            y="Average Churn Probability",
            text="Average Churn Probability",
            color="Risk Category",
            color_discrete_map={
                "Low": "#14B8A6",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            },
            title="Average Predicted Churn Probability"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            yaxis_title="Average Churn Probability (%)",
            xaxis_title="Risk Category"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:
        st.info("Average probability information is unavailable.")

    st.markdown("---")

    # ---------------------------------------------------------
    # CUSTOMER FILTERING AND SEARCH
    # ---------------------------------------------------------

    st.subheader("4. Find and Analyze Customers")

    col1, col2 = st.columns(2)

    with col1:
        selected_risk = st.selectbox(
            "Filter by Risk Category",
            ["All", "Low", "Medium", "High"]
        )

    with col2:
        search_customer = st.text_input(
            "Search Customer ID",
            placeholder="Enter customer ID..."
        )

    filtered = risk_data_display.copy()

    if selected_risk != "All":

        filtered = filtered[
            filtered["RiskCategoryDisplay"] == selected_risk
        ]

    if search_customer.strip():

        filtered = filtered[
            filtered[customer_id_col]
            .astype(str)
            .str.contains(
                search_customer.strip(),
                case=False,
                na=False
            )
        ]

    # ---------------------------------------------------------
    # FILTERED CUSTOMER TABLE
    # ---------------------------------------------------------

    st.markdown("#### Customer Risk Details")

    display_columns = [
        customer_id_col,
        "ProbabilityPercent",
        "RiskCategoryDisplay",
        churn_col
    ]

    display_columns = [
        column for column in display_columns
        if column in filtered.columns
    ]

    if not filtered.empty:

        filtered_sorted = filtered.sort_values(
            "ProbabilityPercent",
            ascending=False
        )

        st.dataframe(
            filtered_sorted[display_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "ProbabilityPercent": st.column_config.NumberColumn(
                    "Churn Probability",
                    format="%.2f%%"
                ),
                "RiskCategoryDisplay": st.column_config.TextColumn(
                    "Risk Category"
                )
            }
        )

        st.caption(
            f"Showing {len(filtered_sorted):,} customers "
            f"out of {total_customers:,} total customers."
        )

        csv_data = filtered_sorted[display_columns].to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Filtered Customer Risk Report",
            data=csv_data,
            file_name="filtered_customer_risk_report.csv",
            mime="text/csv",
            width="stretch"
        )

    else:

        st.warning(
            "No customers found for the selected filters. "
            "Try another risk category or customer ID."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # RETENTION RECOMMENDATIONS
    # ---------------------------------------------------------

    st.subheader("5. Risk-Based Retention Recommendations")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("#### 🔴 High Risk")

        st.write(
            f"**{high_risk_count:,} customers**"
        )

        st.write(
            "Prioritize these customers for immediate retention "
            "attention."
        )

        st.write(
            "- Personal retention calls\n"
            "- Special retention offers\n"
            "- Review service complaints"
        )

    with col2:

        st.markdown("#### 🟡 Medium Risk")

        st.write(
            f"**{medium_risk_count:,} customers**"
        )

        st.write(
            "Monitor these customers and identify early warning signs."
        )

        st.write(
            "- Regular engagement\n"
            "- Service quality checks\n"
            "- Targeted promotions"
        )

    with col3:

        st.markdown("#### 🟢 Low Risk")

        st.write(
            f"**{low_risk_count:,} customers**"
        )

        st.write(
            "Focus on maintaining customer satisfaction and loyalty."
        )

        st.write(
            "- Loyalty rewards\n"
            "- Positive customer experience\n"
            "- Periodic feedback"
        )

    st.info(
        "Risk categories are based on predicted churn probabilities: "
        "Low = below 30%, Medium = 30% to below 60%, "
        "and High = 60% or above. These scores indicate model estimates, "
        "not guaranteed customer behavior."
    )

# ---------------------------------------------------------
# 5. EXPLAINABLE AI
# ---------------------------------------------------------

elif page == "Explainable AI":

    st.title("🧠 Explainable AI – SHAP Analysis")
    st.markdown("### Understand why the model predicts customer churn")
    st.caption(
        "Explore global feature importance and individual customer "
        "explanations using SHAP (SHapley Additive exPlanations)."
    )

    st.markdown("---")

    st.info(
        "SHAP explains how individual features contribute to model "
        "predictions. It helps make machine learning decisions "
        "more interpretable."
    )

    # ---------------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # ---------------------------------------------------------

    st.subheader("1. Global Feature Importance")

    if SHAP_IMPORTANCE_FILE.exists():

        shap_data = load_csv(SHAP_IMPORTANCE_FILE)

        feature_col = find_column(
            shap_data,
            [
                "Feature",
                "feature",
                "Feature Name",
                "feature_name"
            ]
        )

        importance_col = find_column(
            shap_data,
            [
                "Mean SHAP",
                "mean_shap",
                "Importance",
                "importance",
                "Mean Absolute SHAP",
                "mean_abs_shap"
            ]
        )

        if feature_col and importance_col:

            shap_data[importance_col] = pd.to_numeric(
                shap_data[importance_col],
                errors="coerce"
            )

            shap_data = shap_data.dropna(
                subset=[importance_col]
            )

            shap_data = shap_data.sort_values(
                importance_col,
                ascending=False
            )

            if not shap_data.empty:

                top_features = shap_data.head(20).copy()

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Features Analyzed",
                        f"{len(shap_data):,}"
                    )

                with col2:
                    st.metric(
                        "Top Feature",
                        str(top_features.iloc[0][feature_col])
                    )

                with col3:
                    st.metric(
                        "Top Feature Importance",
                        f"{top_features.iloc[0][importance_col]:.4f}"
                    )

                st.markdown("#### Top 20 Features Influencing Predictions")

                fig = px.bar(
                    top_features.sort_values(
                        importance_col,
                        ascending=True
                    ),
                    x=importance_col,
                    y=feature_col,
                    orientation="h",
                    text=importance_col,
                    labels={
                        importance_col: "Mean Absolute SHAP Value",
                        feature_col: "Feature"
                    }
                )

                fig.update_traces(
                    texttemplate="%{text:.4f}",
                    textposition="outside"
                )

                fig.update_layout(
                    template="plotly_dark",
                    showlegend=False,
                    height=650,
                    yaxis_title="Feature",
                    xaxis_title="Mean Absolute SHAP Value"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

                with st.expander(
                    "View Complete Feature Importance Data"
                ):

                    st.dataframe(
                        shap_data,
                        hide_index=True,
                        width="stretch"
                    )

                    shap_csv = shap_data.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download SHAP Feature Importance",
                        data=shap_csv,
                        file_name="shap_feature_importance.csv",
                        mime="text/csv"
                    )

            else:
                st.warning(
                    "No valid SHAP importance values were found."
                )

        else:
            st.warning(
                "Could not identify the feature and importance columns "
                "in the SHAP CSV."
            )

            st.write(
                "Available columns:",
                list(shap_data.columns)
            )

    else:
        st.warning(
            "SHAP feature importance CSV was not found."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # SHAP VISUALIZATIONS
    # ---------------------------------------------------------

    st.subheader("2. SHAP Visualizations")

    st.write(
        "These visualizations show global feature influence "
        "and the explanation for an individual customer."
    )

    shap_images = [
        ("Global SHAP Summary", "14_shap_summary.png"),
        ("SHAP Feature Importance", "15_shap_feature_importance.png"),
        ("Individual Customer Explanation", "16_individual_customer_explanation.png")
    ]

    available_images = [
        (image_title, filename)
        for image_title, filename in shap_images
        if (CHART_DIR / filename).exists()
    ]

    if available_images:

        for i in range(0, len(available_images), 2):

            col1, col2 = st.columns(2)

            with col1:

                image_title, filename = available_images[i]

                st.markdown(f"**{image_title}**")

                st.image(
                    str(CHART_DIR / filename),
                    width="stretch"
                )

            if i + 1 < len(available_images):

                with col2:

                    image_title, filename = available_images[i + 1]

                    st.markdown(f"**{image_title}**")

                    st.image(
                        str(CHART_DIR / filename),
                        width="stretch"
                    )

    else:

        st.warning(
            "No SHAP visualization images were found in the charts folder."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # INDIVIDUAL CUSTOMER EXPLANATION
    # ---------------------------------------------------------

    st.subheader("3. Individual Customer SHAP Explanation")

    if INDIVIDUAL_SHAP_FILE.exists():

        individual_data = load_csv(
            INDIVIDUAL_SHAP_FILE
        )

        if not individual_data.empty:

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Explanation Records",
                    f"{len(individual_data):,}"
                )

            with col2:
                st.metric(
                    "Features Available",
                    f"{len(individual_data.columns):,}"
                )

            st.write(
                "The following table contains the saved SHAP "
                "contributions for the selected individual customer "
                "used during model explanation."
            )

            individual_feature_col = find_column(
                individual_data,
                [
                    "Feature",
                    "feature",
                    "Feature Name",
                    "feature_name"
                ]
            )

            individual_value_col = find_column(
                individual_data,
                [
                    "SHAP Value",
                    "shap_value",
                    "SHAP",
                    "Contribution",
                    "contribution"
                ]
            )

            if individual_feature_col and individual_value_col:

                individual_data[individual_value_col] = pd.to_numeric(
                    individual_data[individual_value_col],
                    errors="coerce"
                )

                individual_data = individual_data.dropna(
                    subset=[individual_value_col]
                )

                individual_data = individual_data.sort_values(
                    individual_value_col,
                    key=lambda values: values.abs(),
                    ascending=False
                )

                fig = px.bar(
                    individual_data,
                    x=individual_value_col,
                    y=individual_feature_col,
                    orientation="h",
                    color=individual_value_col,
                    color_continuous_scale="RdBu_r",
                    title="Individual Feature Contributions"
                )

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_title="SHAP Value",
                    yaxis_title="Feature",
                    height=550
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            with st.expander(
                "View Individual SHAP Contribution Data"
            ):

                st.dataframe(
                    individual_data,
                    hide_index=True,
                    width="stretch"
                )

            individual_csv = individual_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Individual SHAP Explanation",
                data=individual_csv,
                file_name="individual_customer_shap.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "The individual SHAP explanation file is empty."
            )

    else:

        st.warning(
            "Individual customer SHAP explanation CSV was not found."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # SHAP INTERPRETATION GUIDE
    # ---------------------------------------------------------

    st.subheader("4. How to Interpret SHAP Values")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Positive SHAP Value")

        st.write(
            "A positive SHAP contribution generally pushes the "
            "model output toward a higher churn prediction."
        )

    with col2:

        st.markdown("#### Negative SHAP Value")

        st.write(
            "A negative SHAP contribution generally pushes the "
            "model output toward a lower churn prediction."
        )

    st.markdown("#### Global Feature Importance")

    st.write(
        "Mean absolute SHAP values show how strongly a feature "
        "influences model predictions on average. They do not show "
        "whether that feature increases or decreases churn."
    )

    st.info(
        "Important: SHAP values explain the behavior of the trained "
        "model. They do not establish cause-and-effect relationships "
        "between customer characteristics and churn."
    )

# ---------------------------------------------------------
# 6. CUSTOMER SEGMENTATION
# ---------------------------------------------------------

elif page == "Customer Segmentation":

    st.title("👥 Customer Segmentation")
    st.markdown("### Understand different groups of customers")
    st.caption(
        "Explore customer segments, compare their behaviour, "
        "and identify differences in churn patterns."
    )

    st.markdown("---")

    if (
        segment_col is None
        or segment_col not in dashboard_data.columns
    ):
        st.warning(
            "Could not identify the segment column in the dataset."
        )
        st.write("Available columns:", list(segments.columns))

    else:
        segment_data = dashboard_data.copy()

        segment_data["_ChurnFlag"] = (
            segment_data[churn_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["yes", "1", "true"])
        )

        segment_counts = (
            segment_data[segment_col]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        segment_counts.columns = ["Segment", "Customers"]

        total_customers = len(segment_data)
        total_segments = segment_data[segment_col].nunique()
        largest_segment = segment_counts.loc[
            segment_counts["Customers"].idxmax()
        ]
        overall_churn = segment_data["_ChurnFlag"].mean() * 100

        # -------------------------------------------------
        # KEY METRICS
        # -------------------------------------------------

        st.subheader("Segmentation Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        col2.metric(
            "Customer Segments",
            total_segments
        )

        col3.metric(
            "Largest Segment",
            str(largest_segment["Segment"])
        )

        col4.metric(
            "Overall Churn Rate",
            f"{overall_churn:.2f}%"
        )

        st.markdown("---")

        # -------------------------------------------------
        # CUSTOMER DISTRIBUTION
        # -------------------------------------------------

        st.subheader("Customer Distribution")

        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                segment_counts,
                names="Segment",
                values="Customers",
                hole=0.55,
                title="Customer Share by Segment",
                template="plotly_dark"
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            st.plotly_chart(fig, width="stretch")

        with col2:
            fig = px.bar(
                segment_counts,
                x="Segment",
                y="Customers",
                text="Customers",
                title="Number of Customers in Each Segment",
                template="plotly_dark"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                yaxis_title="Number of Customers",
                xaxis_title="Customer Segment"
            )

            st.plotly_chart(fig, width="stretch")

        st.markdown("---")

        # -------------------------------------------------
        # SEGMENT BEHAVIOUR
        # -------------------------------------------------

        st.subheader("Customer Behaviour Analysis")

        numeric_features = [
            col for col in [
                "tenure",
                "MonthlyCharges",
                "TotalCharges",
                "service_adoption_count",
                "service_adoption_score"
            ]
            if col in segment_data.columns
        ]

        if numeric_features:

            selected_feature = st.selectbox(
                "Choose a feature to compare",
                numeric_features
            )

            fig = px.box(
                segment_data,
                x=segment_col,
                y=selected_feature,
                color=segment_col,
                title=f"{selected_feature} Across Customer Segments",
                template="plotly_dark"
            )

            fig.update_layout(
                xaxis_title="Customer Segment",
                yaxis_title=selected_feature,
                showlegend=False
            )

            st.plotly_chart(fig, width="stretch")

        else:
            st.info("No numeric features are available for comparison.")

        st.markdown("---")

        # -------------------------------------------------
        # CHURN RATE COMPARISON
        # -------------------------------------------------

        st.subheader("Churn Analysis by Segment")

        segment_churn = (
            segment_data.groupby(segment_col)
            .agg(
                Customers=("_ChurnFlag", "size"),
                Churned_Customers=("_ChurnFlag", "sum"),
                Churn_Rate=("_ChurnFlag", "mean")
            )
            .reset_index()
        )

        segment_churn["Churn_Rate"] = (
            segment_churn["Churn_Rate"] * 100
        ).round(2)

        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                segment_churn,
                x=segment_col,
                y="Churn_Rate",
                text="Churn_Rate",
                title="Churn Rate Across Segments",
                template="plotly_dark"
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )

            fig.update_layout(
                yaxis_title="Churn Rate (%)",
                xaxis_title="Customer Segment"
            )

            st.plotly_chart(fig, width="stretch")

        with col2:
            fig = px.bar(
                segment_churn,
                x=segment_col,
                y="Churned_Customers",
                text="Churned_Customers",
                title="Churned Customers by Segment",
                template="plotly_dark"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                yaxis_title="Number of Churned Customers",
                xaxis_title="Customer Segment"
            )

            st.plotly_chart(fig, width="stretch")

        st.markdown("---")

        # -------------------------------------------------
        # SEGMENT PROFILE
        # -------------------------------------------------

        st.subheader("Detailed Segment Profiles")

        if numeric_features:

            segment_summary = (
                segment_data.groupby(segment_col)[numeric_features]
                .mean(numeric_only=True)
                .round(2)
            )

            segment_summary["Total Customers"] = (
                segment_data.groupby(segment_col).size()
            )

            segment_summary["Churn Rate (%)"] = (
                segment_data.groupby(segment_col)["_ChurnFlag"]
                .mean() * 100
            ).round(2)

            st.dataframe(
                segment_summary,
                width="stretch"
            )

        st.markdown("---")

        # -------------------------------------------------
        # SEGMENT INTERPRETATION
        # -------------------------------------------------

        st.subheader("Segment Insights")

        for _, row in segment_churn.iterrows():

            segment_name = row[segment_col]
            customer_count = int(row["Customers"])
            churn_rate = row["Churn_Rate"]

            with st.container(border=True):

                st.markdown(
                    f"**Customer Segment {segment_name}**"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Customers",
                    f"{customer_count:,}"
                )

                col2.metric(
                    "Churned Customers",
                    f"{int(row['Churned_Customers']):,}"
                )

                col3.metric(
                    "Churn Rate",
                    f"{churn_rate:.2f}%"
                )

                if churn_rate > overall_churn:
                    st.warning(
                        "This segment has a higher churn rate "
                        "than the overall customer base."
                    )
                else:
                    st.success(
                        "This segment has a churn rate at or below "
                        "the overall customer rate."
                    )

        st.caption(
            "Note: Customer segments are generated using clustering. "
            "Segment numbers are identifiers, not rankings. "
            "The clustering results indicate patterns in the data "
            "and should not be treated as definitive customer categories."
        )



# ---------------------------------------------------------
# NEW CUSTOMER PREDICTION
# ---------------------------------------------------------

elif page == "New Customer Prediction":

    st.title("🆕 New Customer Churn Prediction")
    st.markdown(
        "### Predict customer churn before it happens"
    )
    st.caption(
        "Enter customer details to estimate their churn probability "
        "using the trained XGBoost model."
    )

    st.markdown("---")

    st.info(
        "Six engineered features are automatically calculated "
        "from the information you provide."
    )

    # ---------------------------------------------------------
    # CUSTOMER INPUT FORM
    # ---------------------------------------------------------

    with st.form("new_customer_form"):

        st.subheader("1. Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

        with col2:
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            tenure = st.number_input(
                "Customer Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12,
                step=1
            )

        col1, col2 = st.columns(2)

        with col1:
            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

        with col2:
            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

        st.markdown("---")
        st.subheader("2. Services Information")

        col1, col2 = st.columns(2)

        with col1:
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        st.markdown("---")
        st.subheader("3. Contract and Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with col2:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=1000.0,
                value=70.0,
                step=1.0
            )

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=1.0
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 Predict Churn Risk",
            type="primary",
            width="stretch"
        )

    # ---------------------------------------------------------
    # PREDICTION PROCESS
    # ---------------------------------------------------------

    if submitted:

        if tenure == 0 and total_charges != 0:
            st.error(
                "For a customer with zero months of tenure, "
                "Total Charges should be zero."
            )

        else:

            # Calculate engineered features

            service_columns_values = [
                phone_service,
                multiple_lines,
                online_security,
                online_backup,
                device_protection,
                tech_support,
                streaming_tv,
                streaming_movies
            ]

            service_adoption_count = sum(
                value == "Yes"
                for value in service_columns_values
            )

            service_adoption_score = (
                service_adoption_count / 8
            ) * 100

            contract_mapping = {
                "Month-to-month": 0,
                "One year": 50,
                "Two year": 100
            }

            contract_stability_score = contract_mapping[contract]

            tenure_risk_score = (
                (72 - tenure) / 72
            ) * 100

            tenure_risk_score = max(
                0,
                min(100, tenure_risk_score)
            )

            is_new_customer = int(tenure <= 12)

            is_month_to_month = int(
                contract == "Month-to-month"
            )

            # Create model input with exact feature names

            new_customer = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "service_adoption_count": service_adoption_count,
                "service_adoption_score": service_adoption_score,
                "contract_stability_score": contract_stability_score,
                "tenure_risk_score": tenure_risk_score,
                "is_new_customer": is_new_customer,
                "is_month_to_month": is_month_to_month
            }])

            try:

                probability = model.predict_proba(
                    new_customer
                )[0][1]

                prediction = model.predict(
                    new_customer
                )[0]

                risk = (
                    "High" if probability >= 0.60
                    else "Medium" if probability >= 0.30
                    else "Low"
                )

                # -------------------------------------------------
                # PREDICTION RESULTS
                # -------------------------------------------------

                st.markdown("---")
                st.subheader("4. Churn Prediction Results")

                st.caption(
                    "The following results are generated by the "
                    "trained XGBoost classification pipeline."
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Churn Probability",
                        f"{probability * 100:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Risk Category",
                        risk
                    )

                with col3:
                    st.metric(
                        "Model Prediction",
                        "Will Churn" if int(prediction) == 1
                        else "Will Not Churn"
                    )

                st.markdown("#### Churn Probability")

                st.progress(float(probability))

                st.caption(
                    f"Predicted probability: {probability * 100:.2f}%"
                )

                # Risk interpretation

                if risk == "High":

                    st.error(
                        "**High Churn Risk**\n\n"
                        "This customer has a high predicted likelihood "
                        "of leaving. Consider prioritizing retention "
                        "outreach and reviewing their service experience."
                    )

                elif risk == "Medium":

                    st.warning(
                        "**Medium Churn Risk**\n\n"
                        "This customer may need additional attention. "
                        "Monitor their engagement and consider suitable "
                        "retention offers."
                    )

                else:

                    st.success(
                        "**Low Churn Risk**\n\n"
                        "This customer currently has a relatively low "
                        "predicted churn probability. Continue providing "
                        "a good customer experience."
                    )

                # -------------------------------------------------
                # AUTOMATICALLY ENGINEERED FEATURES
                # -------------------------------------------------

                st.markdown("---")
                st.subheader("5. Model Insights")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Service Adoption",
                        f"{service_adoption_count}/8"
                    )

                with col2:
                    st.metric(
                        "Contract Stability",
                        f"{contract_stability_score}/100"
                    )

                with st.expander(
                    "View All Six Automatically Engineered Features"
                ):

                    engineered_features = {
                        "service_adoption_count": service_adoption_count,
                        "service_adoption_score": service_adoption_score,
                        "contract_stability_score": contract_stability_score,
                        "tenure_risk_score": tenure_risk_score,
                        "is_new_customer": is_new_customer,
                        "is_month_to_month": is_month_to_month
                    }

                    engineered_df = pd.DataFrame(
                        list(engineered_features.items()),
                        columns=["Feature", "Calculated Value"]
                    )

                    st.dataframe(
                        engineered_df,
                        hide_index=True,
                        width="stretch"
                    )

                with st.expander("View Complete Model Input"):

                    st.dataframe(
                        new_customer,
                        hide_index=True,
                        width="stretch"
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    else:

        st.markdown("---")
        st.subheader("Ready to Predict?")
        st.write(
            "Fill in the customer information above and click "
            "**Predict Churn Risk** to generate a prediction."
        )


# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------

elif page == "Model Evaluation":

    st.title("📊 Model Evaluation")
    st.markdown("### Machine Learning Performance & Comparison")
    st.caption(
        "Evaluate and compare six machine learning algorithms "
        "used to predict customer churn."
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # LOAD AND VALIDATE MODEL RESULTS
    # ---------------------------------------------------------

    evaluation_file = REPORT_DIR / "model_comparison.csv"

    if not evaluation_file.exists():
        show_missing_file(evaluation_file)
        st.stop()

    evaluation_data = load_csv(evaluation_file)

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC"
    ]

    missing_columns = [
        col for col in ["Model"] + metric_columns
        if col not in evaluation_data.columns
    ]

    if missing_columns:
        st.error(
            f"Missing columns in model_comparison.csv: {missing_columns}"
        )
        st.stop()

    for col in metric_columns:
        evaluation_data[col] = pd.to_numeric(
            evaluation_data[col], errors="coerce"
        )

    evaluation_data = evaluation_data.dropna(
        subset=["Model"] + metric_columns
    )

    if evaluation_data.empty:
        st.warning("No valid model evaluation results found.")
        st.stop()

    # ---------------------------------------------------------
    # PERFORMANCE HIGHLIGHTS
    # ---------------------------------------------------------

    best_f1 = evaluation_data.loc[
        evaluation_data["F1 Score"].idxmax()
    ]

    best_auc = evaluation_data.loc[
        evaluation_data["ROC-AUC"].idxmax()
    ]

    best_prauc = evaluation_data.loc[
        evaluation_data["PR-AUC"].idxmax()
    ]

    st.subheader("Performance Highlights")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Best F1 Score",
            f"{best_f1['F1 Score']:.2%}",
            str(best_f1["Model"])
        )

    with col2:
        st.metric(
            "Best ROC-AUC",
            f"{best_auc['ROC-AUC']:.2%}",
            str(best_auc["Model"])
        )

    with col3:
        st.metric(
            "Best PR-AUC",
            f"{best_prauc['PR-AUC']:.2%}",
            str(best_prauc["Model"])
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # MODEL COMPARISON TABLE
    # ---------------------------------------------------------

    st.subheader("Comparison of All Machine Learning Models")

    st.caption(
        "Performance scores of all evaluated classification algorithms."
    )

    display_data = evaluation_data.copy()

    st.dataframe(
        display_data.style.format({
            col: "{:.2%}" for col in metric_columns
        }),
        width="stretch",
        hide_index=True
    )

    st.markdown("---")

    # ---------------------------------------------------------
    # INTERACTIVE PERFORMANCE COMPARISON
    # ---------------------------------------------------------

    st.subheader("Interactive Performance Comparison")

    selected_metrics = st.multiselect(
        "Choose evaluation metrics",
        metric_columns,
        default=["Accuracy", "Precision", "Recall", "F1 Score"]
    )

    if selected_metrics:

        chart_data = evaluation_data.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".1%",
            title="Machine Learning Model Performance",
            color_discrete_sequence=[
                "#14B8A6",
                "#3B82F6",
                "#F59E0B",
                "#F43F5E",
                "#8B5CF6",
                "#06B6D4"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            height=480,
            yaxis_title="Performance Score",
            yaxis_tickformat=".0%",
            xaxis_title="Machine Learning Model",
            legend_title="Evaluation Metrics",
            yaxis_range=[0, 1.05],
            margin=dict(t=70, b=40, l=30, r=20)
        )

        st.plotly_chart(fig, width="stretch")

    else:
        st.info("Select at least one metric to display the chart.")

    st.markdown("---")

    # ---------------------------------------------------------
    # ROC CURVE AND CONFUSION MATRIX
    # ---------------------------------------------------------

    st.subheader("Model Evaluation Visualizations")

    col1, col2 = st.columns(2)

    roc_file = CHART_DIR / "10_model_roc_comparison.png"
    confusion_file = CHART_DIR / "11_best_model_confusion_matrix.png"

    with col1:
        st.markdown("#### ROC Curve Comparison")

        if roc_file.exists():
            st.image(
                str(roc_file),
                caption="ROC Curve Comparison of Six ML Models",
                width="stretch"
            )
        else:
            st.warning("ROC comparison chart not found.")

    with col2:
        st.markdown("#### Best Model Confusion Matrix")

        if confusion_file.exists():
            st.image(
                str(confusion_file),
                caption="XGBoost Confusion Matrix",
                width="stretch"
            )
        else:
            st.warning("Confusion matrix image not found.")

    st.markdown("---")

    # ---------------------------------------------------------
    # EVALUATION SUMMARY
    # ---------------------------------------------------------

    st.subheader("Evaluation Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Model Performance Insights")

        st.write(f"**Models evaluated:** {len(evaluation_data)}")
        st.write(f"**Best F1 Score:** {best_f1['Model']}")
        st.write(f"**Best ROC-AUC:** {best_auc['Model']}")
        st.write(f"**Best PR-AUC:** {best_prauc['Model']}")

    with col2:
        st.markdown("#### Selected Project Model")

        st.markdown("### 🤖 XGBoost")

        st.write(
            "XGBoost is the selected model used by the project "
            "for customer churn prediction."
        )

        st.caption(
            "Model selection and final performance validation "
            "will be improved in the model improvement phase."
        )

    st.markdown("---")

    st.info(
        "Note: These metrics are from the existing test-set evaluation. "
        "A separate validation and final test procedure will be "
        "introduced during the model improvement phase."
    )


# ---------------------------------------------------------
# DOWNLOADABLE REPORTS
# ---------------------------------------------------------

elif page == "Downloadable Reports":

    st.title("📥 Downloadable Reports")
    st.markdown("### Project Data & Analytical Results")
    st.caption(
        "Access and download the datasets, model evaluation results, "
        "customer risk reports and Explainable AI outputs."
    )

    st.markdown("---")

    report_files = [
        {
            "title": "Customer Risk Scores",
            "icon": "⚠️",
            "description": "Customer-wise predicted churn probabilities and risk categories.",
            "path": DATASET_DIR / "customer_risk_scores.csv",
            "filename": "customer_risk_scores.csv"
        },
        {
            "title": "Customer Segmentation Results",
            "icon": "👥",
            "description": "Customer records with their assigned cluster information.",
            "path": DATASET_DIR / "segmented_telco_churn.csv",
            "filename": "customer_segmentation_results.csv"
        },
        {
            "title": "Model Comparison Results",
            "icon": "📊",
            "description": "Performance metrics of all six machine learning models.",
            "path": REPORT_DIR / "model_comparison.csv",
            "filename": "model_comparison_results.csv"
        },
        {
            "title": "SHAP Feature Importance",
            "icon": "🧠",
            "description": "Global feature importance calculated using SHAP values.",
            "path": SHAP_IMPORTANCE_FILE,
            "filename": "shap_feature_importance.csv"
        },
        {
            "title": "Individual Customer SHAP Explanation",
            "icon": "🔍",
            "description": "SHAP contribution values explaining an individual customer's prediction.",
            "path": INDIVIDUAL_SHAP_FILE,
            "filename": "individual_customer_shap_explanation.csv"
        }
    ]

    # ---------------------------------------------------------
    # REPORT OVERVIEW
    # ---------------------------------------------------------

    st.subheader("Available Project Reports")

    total_reports = len(report_files)
    available_reports = sum(
        1 for report in report_files if report["path"].exists()
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Reports", total_reports)

    with col2:
        st.metric("Available Reports", available_reports)

    with col3:
        st.metric("Unavailable Reports", total_reports - available_reports)

    st.markdown("---")

    st.write(
        "Select a report below to view its information and download "
        "the corresponding CSV file."
    )

    # ---------------------------------------------------------
    # REPORT DOWNLOAD CARDS
    # ---------------------------------------------------------

    for index, report in enumerate(report_files):

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(
                    f"### {report['icon']} {report['title']}"
                )

                st.write(report["description"])

                if report["path"].exists():

                    try:
                        report_df = load_csv(report["path"])

                        st.caption(
                            f"Records: {len(report_df):,}  |  "
                            f"Columns: {len(report_df.columns)}"
                        )

                        st.success("Report ready")

                    except Exception as error:
                        st.error(f"Could not read report: {error}")
                        continue

                else:
                    st.warning(
                        f"Report file not found: {report['path'].name}"
                    )
                    continue

            with col2:
                st.write("")
                st.write("")

                st.download_button(
                    label="⬇️ Download CSV",
                    data=report_df.to_csv(index=False).encode("utf-8"),
                    file_name=report["filename"],
                    mime="text/csv",
                    key=f"download_{report['filename']}",
                    width="stretch"
                )

    st.markdown("---")

    # ---------------------------------------------------------
    # REPORT INFORMATION
    # ---------------------------------------------------------

    st.subheader("About These Reports")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **📊 Analytical Reports**
        - Customer churn risk scores
        - Customer segmentation results
        - Machine learning model comparison
        """)

    with col2:
        st.markdown("""
        **🧠 Explainable AI Reports**
        - Global SHAP feature importance
        - Individual customer explanations
        - Model prediction contribution values
        """)

    st.markdown("---")

    if available_reports == total_reports:
        st.success(
            "All project reports are available and ready to download."
        )
    else:
        st.warning(
            f"{available_reports} out of {total_reports} reports are available."
        )

    st.caption(
        "Adaptive Churn Analytics | Project Reports | CSV Format"
    )


# Footer
st.markdown("---")
st.caption(
    "Adaptive Churn Analytics | Major Project | "
    "Machine Learning • XGBoost • SHAP • Streamlit"
)

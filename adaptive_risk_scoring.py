
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

print("========== ADAPTIVE RISK SCORING STARTED ==========")

# 1. Create output folders

os.makedirs("reports/charts", exist_ok=True)

# 2. Load engineered dataset

df = pd.read_csv("dataset/engineered_telco_churn.csv")

print("\nDataset Shape:", df.shape)

# 3. Load the trained XGBoost pipeline

model = joblib.load("models/best_churn_model.joblib")

print("\nTrained ML Model Loaded Successfully!")

# 4. Recreate the original stratified test split
# This ensures we score the same unseen customers used in Stage 7.

X = df.drop(columns=["customerID", "Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

train_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=y
)

test_df = df.iloc[test_indices].copy()

X_test = test_df.drop(
    columns=["customerID", "Churn"]
)

actual_churn = test_df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nTest Customers:", len(test_df))

# 5. Calculate churn probabilities

churn_probabilities = model.predict_proba(X_test)[:, 1]

# Convert probability into percentage

test_df["ChurnProbability"] = (
    churn_probabilities * 100
)

# 6. Generate predicted churn labels
# Default classification threshold = 0.50

test_df["PredictedChurn"] = (
    churn_probabilities >= 0.50
).astype(int)

# 7. Assign customer risk categories

def assign_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


test_df["RiskCategory"] = (
    test_df["ChurnProbability"]
    .apply(lambda x: assign_risk(x / 100))
)

# 8. Generate retention recommendations

def retention_recommendation(risk):

    if risk == "High Risk":
        return "Priority retention campaign"

    elif risk == "Medium Risk":
        return "Engagement and follow-up"

    else:
        return "Regular customer engagement"


test_df["Recommendation"] = (
    test_df["RiskCategory"]
    .apply(retention_recommendation)
)

# 9. Add actual churn for retrospective evaluation only

test_df["ActualChurn"] = actual_churn.values

# 10. Display sample customer risk scores

print("\n========== CUSTOMER RISK RESULTS ==========")

display_columns = [
    "customerID",
    "ChurnProbability",
    "PredictedChurn",
    "RiskCategory",
    "Recommendation"
]

print(
    test_df[display_columns]
    .head(15)
    .round(2)
    .to_string(index=False)
)

# 11. Customer risk distribution

risk_distribution = (
    test_df["RiskCategory"]
    .value_counts()
    .reindex(
        ["Low Risk", "Medium Risk", "High Risk"],
        fill_value=0
    )
)

print("\nCustomer Risk Distribution:")
print(risk_distribution)

# 12. Actual churn rate by risk category

risk_performance = test_df.groupby(
    "RiskCategory"
).agg(
    CustomerCount=("customerID", "count"),
    AverageChurnProbability=("ChurnProbability", "mean"),
    ActualChurnRate=("ActualChurn", "mean")
).reindex(
    ["Low Risk", "Medium Risk", "High Risk"]
)

risk_performance["ActualChurnRate"] *= 100

print("\nRisk Category Performance:")
print(risk_performance.round(2))

# 13. Save customer risk distribution chart

plt.figure(figsize=(8, 5))

risk_distribution.plot(
    kind="bar",
    rot=0
)

plt.title("Customer Risk Category Distribution")
plt.xlabel("Risk Category")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    "reports/charts/12_customer_risk_distribution.png"
)

plt.close()

# 14. Save actual churn rate by risk category

plt.figure(figsize=(8, 5))

risk_performance["ActualChurnRate"].plot(
    kind="bar",
    rot=0
)

plt.title("Actual Churn Rate by Predicted Risk Category")
plt.xlabel("Risk Category")
plt.ylabel("Actual Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    "reports/charts/13_actual_churn_by_risk.png"
)

plt.close()

# 15. Save complete risk scoring results

test_df.to_csv(
    "dataset/customer_risk_scores.csv",
    index=False
)

risk_performance.to_csv(
    "reports/risk_category_performance.csv"
)

print("\nRisk Scoring Dataset Saved!")
print("Location: dataset/customer_risk_scores.csv")

print("\nRisk Distribution Chart Saved!")
print("Actual Churn Analysis Chart Saved!")

print("\n========== ADAPTIVE RISK SCORING COMPLETED ==========")

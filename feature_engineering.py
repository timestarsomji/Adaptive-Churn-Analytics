
import pandas as pd

input_path = "dataset/cleaned_telco_churn.csv"
output_path = "dataset/engineered_telco_churn.csv"

print("========== FEATURE ENGINEERING STARTED ==========")

df = pd.read_csv(input_path)

print("\nOriginal Dataset Shape:", df.shape)

# 1. Service Adoption Score

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

df["service_adoption_count"] = (
    df[service_columns] == "Yes"
).sum(axis=1)

df["service_adoption_score"] = (
    df["service_adoption_count"] / len(service_columns)
) * 100


# 2. Contract Stability Score

contract_mapping = {
    "Month-to-month": 0,
    "One year": 50,
    "Two year": 100
}

df["contract_stability_score"] = (
    df["Contract"].map(contract_mapping)
)


# 3. Tenure Risk Score

df["tenure_risk_score"] = (
    (72 - df["tenure"]) / 72
) * 100

df["tenure_risk_score"] = df[
    "tenure_risk_score"
].clip(0, 100)


# 4. New Customer Indicator

df["is_new_customer"] = (
    df["tenure"] <= 12
).astype(int)


# 5. Monthly Contract Indicator

df["is_month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)


# 6. Display New Features

new_features = [
    "service_adoption_count",
    "service_adoption_score",
    "contract_stability_score",
    "tenure_risk_score",
    "is_new_customer",
    "is_month_to_month"
]

print("\nNew Feature Values:")
print(df[new_features].head(10))


# 7. Feature Statistics

print("\nFeature Statistics:")
print(df[new_features].describe().round(2))


# 8. Save Engineered Dataset

df.to_csv(output_path, index=False)

print("\nOriginal Columns:", 21)
print("New Features Created:", len(new_features))
print("Final Dataset Shape:", df.shape)

print("\nEngineered Dataset Saved Successfully!")
print("Location:", output_path)

print("\n========== FEATURE ENGINEERING COMPLETED ==========")

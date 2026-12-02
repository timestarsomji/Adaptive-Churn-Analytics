
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("dataset/cleaned_telco_churn.csv")

os.makedirs("reports/charts", exist_ok=True)

sns.set_theme(style="whitegrid")

print("========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Overall Churn Distribution

churn_counts = df["Churn"].value_counts()

print("\n1. Churn Distribution:")
print(churn_counts)

print("\nChurn Percentage:")
print((churn_counts / len(df) * 100).round(2))

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.savefig("reports/charts/01_churn_distribution.png")
plt.close()


# 2. Churn Rate by Contract Type

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

print("\n2. Churn Rate by Contract:")
print(contract_churn.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=contract_churn.index, y=contract_churn.values)
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.savefig("reports/charts/02_contract_churn.png")
plt.close()


# 3. Churn Rate by Tenure Groups

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 60, 72],
    labels=["0-12", "13-24", "25-48", "49-60", "61-72"]
)

tenure_churn = (
    df.groupby("TenureGroup", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print("\n3. Churn Rate by Tenure:")
print(tenure_churn.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=tenure_churn.index, y=tenure_churn.values)
plt.title("Churn Rate by Customer Tenure")
plt.xlabel("Tenure (Months)")
plt.ylabel("Churn Rate (%)")
plt.savefig("reports/charts/03_tenure_churn.png")
plt.close()


# 4. Churn Rate by Payment Method

payment_churn = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

print("\n4. Churn Rate by Payment Method:")
print(payment_churn.round(2))

plt.figure(figsize=(10, 5))
sns.barplot(x=payment_churn.index, y=payment_churn.values)
plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=15)
plt.savefig("reports/charts/04_payment_churn.png")
plt.close()


# 5. Churn Rate by Internet Service

internet_churn = (
    df.groupby("InternetService")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

print("\n5. Churn Rate by Internet Service:")
print(internet_churn.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=internet_churn.index, y=internet_churn.values)
plt.title("Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Rate (%)")
plt.savefig("reports/charts/05_internet_churn.png")
plt.close()


# 6. Churn Rate by Tech Support

support_churn = (
    df.groupby("TechSupport")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

print("\n6. Churn Rate by Tech Support:")
print(support_churn.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=support_churn.index, y=support_churn.values)
plt.title("Churn Rate by Tech Support")
plt.xlabel("Tech Support")
plt.ylabel("Churn Rate (%)")
plt.savefig("reports/charts/06_tech_support_churn.png")
plt.close()


# 7. Monthly Charges vs Churn

print("\n7. Average Monthly Charges by Churn:")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")
plt.savefig("reports/charts/07_monthly_charges.png")
plt.close()


# 8. Numerical Correlation Heatmap

df["ChurnNumeric"] = df["Churn"].map({"No": 0, "Yes": 1})

numeric_columns = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "ChurnNumeric"
]

correlation = df[numeric_columns].corr()

print("\n8. Numerical Correlation:")
print(correlation.round(2))

plt.figure(figsize=(9, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Customer Churn Correlation Heatmap")
plt.savefig("reports/charts/08_correlation_heatmap.png")
plt.close()


print("\n========== EDA COMPLETED ==========")
print("All charts saved in reports/charts/")

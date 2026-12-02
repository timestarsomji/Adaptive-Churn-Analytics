
import pandas as pd

file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("\n========== DATA QUALITY CHECK ==========")

print("\n1. Blank values in each column:")

for col in df.columns:
    if df[col].dtype == "object":
        blank_count = df[col].astype(str).str.strip().eq("").sum()

        if blank_count > 0:
            print(col, ":", blank_count)

print("\n2. Checking TotalCharges:")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

print("\n3. Customers with missing TotalCharges:")

print(
    df[df["TotalCharges"].isnull()][
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
    ]
)

print("\n4. Data types after conversion:")

print(df.dtypes)

print("\n5. Dataset shape:")

print(df.shape)

print("\n========== QUALITY CHECK COMPLETED ==========")

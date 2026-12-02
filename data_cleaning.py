
import pandas as pd
import os

input_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
output_path = "dataset/cleaned_telco_churn.csv"

print("========== DATA CLEANING STARTED ==========")

df = pd.read_csv(input_path)

print("\nOriginal Dataset Shape:", df.shape)

# 1. Remove unnecessary whitespace from text columns
for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].str.strip()

# 2. Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nMissing TotalCharges Before Cleaning:")
print(df["TotalCharges"].isnull().sum())

# 3. Handle missing TotalCharges
df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing TotalCharges After Cleaning:")
print(df["TotalCharges"].isnull().sum())

# 4. Check and remove duplicate records
print("\nDuplicate Records Before Cleaning:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

# 5. Check all missing values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 6. Verify dataset information
print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Data Types:")
print(df.dtypes)

# 7. Save cleaned dataset
os.makedirs("dataset", exist_ok=True)

df.to_csv(output_path, index=False)

print("\nCleaned Dataset Saved Successfully!")
print("File Location:", output_path)

print("\n========== DATA CLEANING COMPLETED ==========")

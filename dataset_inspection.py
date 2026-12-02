
import pandas as pd
import os

file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

if not os.path.exists(file_path):
    print("Dataset file not found. Check the file name and location.")
else:
    df = pd.read_csv(file_path)

    print("\n========== DATASET INFORMATION ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    print("\nDataset Inspection Completed!")

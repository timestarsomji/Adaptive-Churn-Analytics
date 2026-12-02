
import os
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

print("========== EXPLAINABLE AI STARTED ==========")

# 1. Create output directories

os.makedirs("reports/charts", exist_ok=True)

# 2. Load engineered dataset

df = pd.read_csv("dataset/engineered_telco_churn.csv")

print("\nDataset Loaded:", df.shape)

# 3. Load trained XGBoost pipeline

model = joblib.load("models/best_churn_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

print("\nXGBoost Pipeline Loaded Successfully!")

# 4. Separate features and target

X = df.drop(columns=["customerID", "Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

if y.isna().any():
    raise ValueError("Unexpected values found in Churn column.")

# 5. Recreate the original test split

train_indices, test_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test = X.iloc[test_indices].copy()

print("\nTest Dataset Shape:", X_test.shape)

# 6. Transform test data using existing preprocessor

X_transformed = preprocessor.transform(X_test)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X_test.index
)

print("\nPreprocessing Completed!")
print("Transformed Feature Shape:", X_transformed.shape)

# 7. Select customers for SHAP analysis

sample_size = min(500, len(X_transformed))

X_sample = X_transformed.sample(
    n=sample_size,
    random_state=42
)

print("\nSHAP Sample Size:", sample_size)

# 8. Initialize SHAP TreeExplainer

print("\nInitializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(classifier)

# 9. Calculate SHAP values

shap_values = explainer.shap_values(
    X_sample.to_numpy()
)

# Handle different SHAP output formats

if isinstance(shap_values, list):

    if len(shap_values) == 2:
        shap_values = shap_values[1]
    else:
        shap_values = shap_values[-1]

elif isinstance(shap_values, np.ndarray):

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

# Handle Explanation objects

if isinstance(shap_values, shap.Explanation):
    shap_values = shap_values.values

shap_values = np.asarray(shap_values)

if shap_values.shape != X_sample.shape:
    raise ValueError(
        f"SHAP shape mismatch: {shap_values.shape}, "
        f"Expected: {X_sample.shape}"
    )

print("\nSHAP Values Calculated Successfully!")
print("SHAP Shape:", shap_values.shape)

# 10. Extract base value for positive class

base_value = explainer.expected_value

base_value = np.asarray(base_value).reshape(-1)

if len(base_value) == 2:
    base_value = float(base_value[1])
else:
    base_value = float(base_value[0])

# 11. Global Feature Importance

mean_importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Importance": mean_importance
})

importance_df = importance_df.sort_values(
    by="Mean_SHAP_Importance",
    ascending=False
)

print("\n========== GLOBAL FEATURE IMPORTANCE ==========")

print(
    importance_df.head(20)
    .round(4)
    .to_string(index=False)
)

# Save global feature importance

importance_df.to_csv(
    "reports/shap_feature_importance.csv",
    index=False
)

# 12. SHAP Summary Plot

print("\nGenerating SHAP Summary Plot...")

shap.summary_plot(
    shap_values,
    X_sample,
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(12, 8)

plt.savefig(
    "reports/charts/14_shap_summary.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()

# 13. SHAP Global Feature Importance Plot

print("\nGenerating SHAP Feature Importance Plot...")

shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(12, 8)

plt.savefig(
    "reports/charts/15_shap_feature_importance.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()

# 14. Individual Customer Explanation

print("\nGenerating Individual Customer Explanation...")

customer_index = 0

original_index = X_sample.index[customer_index]

customer_id = df.loc[
    original_index,
    "customerID"
]

customer_features = X_sample.iloc[
    customer_index
]

customer_shap_values = shap_values[
    customer_index
]

# Generate individual SHAP explanation

customer_explanation = shap.Explanation(
    values=customer_shap_values,
    base_values=base_value,
    data=customer_features.values,
    feature_names=list(feature_names)
)

# Generate waterfall plot

shap.plots.waterfall(
    customer_explanation,
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(12, 8)

plt.savefig(
    "reports/charts/16_individual_customer_explanation.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()

# 15. Display individual customer information

customer_probability = model.predict_proba(
    X_test.loc[[original_index]]
)[0, 1]

print("\n========== INDIVIDUAL CUSTOMER EXPLANATION ==========")

print("Customer ID:", customer_id)

print(
    "Predicted Churn Probability:",
    round(customer_probability * 100, 2), "%"
)

# Identify top contributing features

individual_importance = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Value": customer_shap_values
})

individual_importance["Absolute_Impact"] = (
    individual_importance["SHAP_Value"].abs()
)

individual_importance = individual_importance.sort_values(
    by="Absolute_Impact",
    ascending=False
)

print("\nTop 10 Contributing Features:")

print(
    individual_importance.head(10)[
        ["Feature", "SHAP_Value"]
    ].round(4).to_string(index=False)
)

# Save individual explanation

individual_importance.to_csv(
    "reports/individual_customer_shap.csv",
    index=False
)

# 16. Save all SHAP reports

print("\n========== SAVED FILES ==========")

print("1. reports/shap_feature_importance.csv")

print("2. reports/individual_customer_shap.csv")

print("3. reports/charts/14_shap_summary.png")

print("4. reports/charts/15_shap_feature_importance.png")

print("5. reports/charts/16_individual_customer_explanation.png")

print("\n========== EXPLAINABLE AI COMPLETED ==========")


import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("========== CUSTOMER SEGMENTATION STARTED ==========")

# 1. Load dataset
df = pd.read_csv("dataset/engineered_telco_churn.csv")

print("\nDataset Shape:", df.shape)

# 2. Select features for clustering
numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges"
]

categorical_features = [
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
    "PaymentMethod"
]

features = numeric_features + categorical_features

X = df[features]

# 3. Preprocess customer information
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X)

print("\nPreprocessing Completed!")
print("Processed Feature Shape:", X_processed.shape)

# 4. Find the best number of clusters
silhouette_scores = {}

print("\nTesting Different Cluster Numbers:")

for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_processed)

    score = silhouette_score(
        X_processed,
        labels,
        sample_size=2000,
        random_state=42
    )

    silhouette_scores[k] = score

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# 5. Select the best K
best_k = max(silhouette_scores, key=silhouette_scores.get)

print("\nBest Number of Clusters:", best_k)

# 6. Train final K-Means model
final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["CustomerSegment"] = final_model.fit_predict(X_processed)

# 7. Cluster sizes
print("\nCustomer Distribution Across Segments:")
print(df["CustomerSegment"].value_counts().sort_index())

# 8. Analyze customer segments
df["ChurnNumeric"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

profile = df.groupby("CustomerSegment").agg(
    CustomerCount=("customerID", "count"),
    AverageTenure=("tenure", "mean"),
    AverageMonthlyCharges=("MonthlyCharges", "mean"),
    AverageServiceAdoption=("service_adoption_score", "mean"),
    ChurnRate=("ChurnNumeric", "mean")
)

profile["ChurnRate"] = profile["ChurnRate"] * 100

print("\nCustomer Segment Profiles:")
print(profile.round(2))

# 9. Save silhouette score graph
os.makedirs("reports/charts", exist_ok=True)

plt.figure(figsize=(8, 5))

plt.plot(
    list(silhouette_scores.keys()),
    list(silhouette_scores.values()),
    marker="o"
)

plt.title("Silhouette Score for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 7))
plt.savefig("reports/charts/09_silhouette_scores.png")
plt.close()

# 10. Save final segmented dataset
df.drop(columns=["ChurnNumeric"]).to_csv(
    "dataset/segmented_telco_churn.csv",
    index=False
)

profile.to_csv("reports/customer_segment_profiles.csv")

print("\nSegmented Dataset Saved Successfully!")
print("Location: dataset/segmented_telco_churn.csv")

print("\n========== CUSTOMER SEGMENTATION COMPLETED ==========")

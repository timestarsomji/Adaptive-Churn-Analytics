
# Adaptive Churn Analytics

An interactive machine learning-based customer churn prediction and analytics platform built using Python, XGBoost, SHAP, and Streamlit.

## Project Overview

Adaptive Churn Analytics is designed to help businesses identify customers who are likely to discontinue their services.

The platform analyzes historical customer data, predicts churn probability, assigns customer risk categories, and provides explainable insights to support customer retention strategies.

It combines machine learning, customer segmentation, risk scoring, and explainable AI in a single interactive dashboard.

## Key Features

- **Customer Analytics:** Explore customer demographics, service usage, contracts, and churn patterns.
- **Churn Prediction:** Predict the likelihood of existing customers leaving.
- **New Customer Prediction:** Generate churn predictions using manually entered customer information.
- **Risk Scoring:** Classify customers into Low, Medium, and High churn-risk categories.
- **Customer Segmentation:** Group customers using clustering techniques.
- **Explainable AI:** Understand model predictions and important features using SHAP.
- **Model Evaluation:** Compare six machine learning algorithms using multiple evaluation metrics.
- **Interactive Dashboard:** Explore analytics through a Streamlit web application.
- **Downloadable Reports:** Export risk scores, segmentation results, model comparisons, and SHAP explanations.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model Storage | Joblib |

## Machine Learning Models

The project evaluates six machine learning algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. K-Nearest Neighbors (KNN)
6. Support Vector Machine (SVM)

Models are compared using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC

XGBoost is used as the deployed prediction model.

## Dataset

The project uses the Telco Customer Churn dataset.

- Total customer records: 7,043
- Original features: 20 input features and 1 target feature
- Target variable: Churn

The dataset contains customer information, service subscriptions, contract details, billing information, and churn status.

### Dataset Source and Attribution

The original dataset is sourced from Kaggle:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Credit: IBM Sample Data Sets / original dataset contributors, as identified by the Kaggle dataset listing.

Processed datasets and analytical files are generated as part of this project. Users should review the original dataset's applicable terms and permissions before redistributing or reusing the data.


## Feature Engineering

Six additional features are created:

1. `service_adoption_count`
2. `service_adoption_score`
3. `contract_stability_score`
4. `tenure_risk_score`
5. `is_new_customer`
6. `is_month_to_month`

These features help represent customer service adoption, contract stability, and tenure-related risk.

## Project Structure

```text
Adaptive-Churn-Analytics/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│
├── dataset/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── cleaned_telco_churn.csv
│   ├── engineered_telco_churn.csv
│   ├── segmented_telco_churn.csv
│   ├── customer_risk_scores.csv
│   └── test_data.csv
│
├── models/
│   └── best_churn_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── charts/
│   ├── model_comparison.csv
│   ├── shap_feature_importance.csv
│   ├── individual_customer_shap.csv
│   ├── customer_segment_profiles.csv
│   └── risk_category_performance.csv
│
├── deployment/
│   ├── app.py
│   ├── requirements.txt
│   ├── dataset/
│   │   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   │   ├── cleaned_telco_churn.csv
│   │   ├── engineered_telco_churn.csv
│   │   ├── segmented_telco_churn.csv
│   │   ├── customer_risk_scores.csv
│   │   └── test_data.csv
│   ├── models/
│   │   └── best_churn_model.joblib
│   └── reports/
│       ├── charts/
│       ├── model_comparison.csv
│       ├── shap_feature_importance.csv
│       └── other analytical reports
│
├── src/
│
├── app.py
├── adaptive_risk_scoring.py
├── customer_segmentation.py
├── data_cleaning.py
├── data_quality_check.py
├── dataset_inspection.py
├── eda_analysis.py
├── explainable_ai.py
├── feature_engineering.py
├── inspect_saved_model.py
├── train_models.py
├── requirements.txt
└── README.md
```

## Installation and Setup

Follow these steps to run Adaptive Churn Analytics on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/timestarsomji/Adaptive-Churn-Analytics.git
```

### 2. Navigate to the Project Directory

```bash
cd Adaptive-Churn-Analytics
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

### 5. Install Dependencies

```bash
pip install -r deployment/requirements.txt
```

### 6. Run the Dashboard

```bash
streamlit run deployment/app.py
```

After running the command, open the local URL displayed in your terminal.

### Important Note

The `deployment/` directory contains the application, trained model, required dataset files, analytical reports, and visualization charts needed to run the deployment version.

The original dataset is credited in the Dataset section. Users should review its applicable terms and permissions before redistributing or reusing it.

## Dashboard Modules

The application contains nine main modules:

1. Overview
2. Customer Analytics
3. Model Evaluation
4. Downloadable Reports
5. Churn Prediction
6. New Customer Prediction
7. Risk Scoring
8. Explainable AI
9. Customer Segmentation

## Explainable AI

SHAP (SHapley Additive exPlanations) is integrated to interpret model predictions.

It helps identify which customer features contribute most to individual predictions and overall model behaviour.

## Risk Classification

Customers are classified using predicted churn probability:

| Risk Category | Probability |
|---|---|
| Low Risk | Below 30% |
| Medium Risk | 30% to below 60% |
| High Risk | 60% or above |

These thresholds are used for dashboard categorization and are not universal business standards.

## Future Enhancements

- Real-time customer data integration
- Automated retention campaign recommendations
- Model monitoring and periodic retraining
- Probability calibration
- Integration with CRM platforms

## Disclaimer

This project is developed for academic and educational purposes using a publicly available customer churn dataset. Predictions represent model estimates and should not be treated as guaranteed customer behaviour.


## Author

**SOMJI**

B.Tech – Computer Science and Engineering  
Third-Year Undergraduate Student

This project was developed as part of an academic and practical learning initiative to explore machine learning, customer churn prediction, customer segmentation, and explainable AI.

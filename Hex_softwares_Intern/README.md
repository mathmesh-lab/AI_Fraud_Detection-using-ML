# Fraudulent E-Commerce Transaction Detection

# Project Overview

This project tackles a critical problem in the e-commerce domain — **detecting fraudulent transactions**. Using real-world transaction data, the objective was to build a reliable machine learning system that can identify fraudulent behavior based on transaction patterns, user profiles, device information, and temporal activity.

The pipeline includes preprocessing, handling imbalanced data, model building with **XGBoost**, and benchmarking against **RandomForest** and **LightGBM** classifiers. Multiple metrics and visualizations were used to validate the robustness of the model.

---

# bjectives

- Analyze e-commerce transaction data for fraud patterns.
- Handle **class imbalance** using SMOTE.
- Train and compare multiple machine learning models.
- Use engineered time-based features to enhance fraud detection.
- Visualize performance using confusion matrix, ROC-AUC, and precision-recall curves.
- Save the best model for deployment or further integration.

---

# Dataset Description

Dataset: `Fraudulent_E-Commerce_Transaction_Data_2.csv`  
Source: Kaggle  
Size: ~18,000 records  
Key Columns:
- `Transaction Amount`
- `Payment Method`
- `Product Category`
- `Customer Age`
- `Device Used`
- `Account Age Days`
- `Transaction Hour`
- `Is Fraudulent` (target)

---

# teps Performed

1. **Data Cleaning & Preprocessing**  
   - Stripped column names, handled missing values (if any).
   - One-hot encoded categorical features.
   - Scaled numerical fields using StandardScaler.

2. **Feature Engineering**  
   - Extracted `is_night_transaction` from `Transaction Hour` (detect off-hour anomalies).

3. **Class Imbalance Handling**  
   - Applied **SMOTE** to balance fraud vs non-fraud records.

4. **Model Training**  
   - Primary Model: `XGBoostClassifier`
   - Comparison Models: `RandomForestClassifier`, `LGBMClassifier`
   - Evaluated on accuracy, precision, recall, F1, ROC-AUC.

5. **Threshold Tuning**  
   - Adjusted XGBoost’s probability threshold to improve **recall**, crucial in fraud detection.

6. **Visualization & Metrics**  
   - Confusion matrix  
   - ROC-AUC Curve  
   - Precision-Recall Curve  
   - Bar plots for class distribution, payment method vs fraud.

---

# Results

| Model             | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|------------------|----------|-----------|--------|----------|---------|
| XGBoost (Tuned)  | 95%      | 0.88      | **0.63** | 0.73     | 0.93    |
| RandomForest      | 93%      | 0.74      | 0.49   | 0.59     | 0.89    |
| LightGBM          | 94%      | 0.79      | 0.55   | 0.65     | 0.91    |

 *XGBoost performed the best overall after SMOTE and threshold tuning.*

---

## 📁 Output Files

- `fraud_model_xgb.joblib` — Final saved model
- `fraud_vs_nonfraud.png` — Class distribution
- `payment_method_fraud.png` — Payment method fraud distribution
- `roc_auc_curve.png`, `confusion_matrix.png`, `precision_recall_curve.png` — Evaluation plots

---

# uture Enhancements

- Integrate real-time API for streaming fraud predictions.
- Use SHAP or LIME for explainable predictions.
- Include more location/device metadata (IP-based anomaly checks).
- Deploy model using Streamlit dashboard or Flask API.

---


# inal Note

This project demonstrates not only the technical know-how in fraud analytics but also a thoughtful approach toward **model reliability**, **interpretability**, and **business impact**. It reflects industry-ready skills in handling real-world data challenges and deploying meaningful machine learning solutions.


import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for clean image saving in terminal environments
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)

# 1. Load your pre-cleaned dataset
df = pd.read_csv('cleaned_data.csv')

# 2. Feature Selection & Data Leakage Prevention
# Dropping constant columns (Count, Country, State), spatial IDs (Zip Code),
# redundant string target (Churn Label), and post-hoc leakage (Churn Score).
feature_cols = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months',
    'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security',
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
    'Monthly Charges', 'Total Charges', 'CLTV'
]

X = df[feature_cols].copy()
y = df['Churn Value']

# 3. Preprocessing for AdaBoost
# One-Hot Encoding prevents decision stumps from treating category codes as ordered numbers.
# Note: Feature scaling is omitted as decision trees split on thresholds, not distances.
categorical_cols = ['Internet Service', 'Contract', 'Payment Method']
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Ensure zero missing values (AdaBoost weak learners do not natively accept NaNs)
X = X.fillna(0)

# 4. Stratified Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Initialize AdaBoost Classifier
# Uses shallow Decision Trees (max_depth=1 stumps) as base weak learners
base_estimator = DecisionTreeClassifier(max_depth=1, random_state=42)
ada_model = AdaBoostClassifier(
    estimator=base_estimator,
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

# ==========================================
# 6. COMPUTATIONAL COST: TRAINING PHASE
# ==========================================
start_train = time.perf_counter()
ada_model.fit(X_train, y_train)
end_train = time.perf_counter()
train_time_sec = end_train - start_train

# ==========================================
# 7. COMPUTATIONAL COST: PREDICTION PHASE
# ==========================================
start_pred = time.perf_counter()
y_pred = ada_model.predict(X_test)
y_prob = ada_model.predict_proba(X_test)[:, 1]
end_pred = time.perf_counter()
pred_time_sec = end_pred - start_pred

# ==========================================
# 8. DETAILED MODEL EVALUATION METRICS
# ==========================================
print("\n" + "="*55)
print("          ADABOOST MODEL PERFORMANCE REPORT")
print("="*55)

# Computational Cost Breakdown
print("\n--- Computational Cost Metrics ---")
print(f"Model Training Time     : {train_time_sec * 1000:.3f} ms ({train_time_sec:.6f} seconds)")
print(f"Model Prediction Time   : {pred_time_sec * 1000:.3f} ms ({pred_time_sec:.6f} seconds)")
print(f"Inference Throughput    : {len(X_test) / pred_time_sec:.2f} rows/second")

# Predictive Accuracy & Discrimination
roc_auc = roc_auc_score(y_test, y_prob)
print("\n--- Predictive Performance ---")
print(f"Overall Accuracy        : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"ROC-AUC Score           : {roc_auc:.4f}")

# Confusion Matrix Breakdown
cm = confusion_matrix(y_test, y_pred)
print("\n--- Confusion Matrix Breakdown ---")
print(f"True Negatives  (Predicted Stayed, Actually Stayed)  : {cm[0, 0]}")
print(f"False Positives (Predicted Churned, Actually Stayed) : {cm[0, 1]} [Type I Error]")
print(f"False Negatives (Predicted Stayed, Actually Churned) : {cm[1, 0]} [Type II Error]")
print(f"True Positives  (Predicted Churned, Actually Churned): {cm[1, 1]}")

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Churned (1)']))

# Feature Importance Table
print("\n--- Top Predictive Features (AdaBoost Gini Importance) ---")
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': ada_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
print(importance_df.to_string(index=False))

# ==========================================
# 9. GENERATE & EXPORT EVALUATION GRAPHS
# ==========================================
print("\n" + "="*55)
print("          EXPORTING EVALUATION CHARTS")
print("="*55)

# Graph 1: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='purple', lw=2, label=f'AdaBoost (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Baseline (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity / Recall)')
plt.title('AdaBoost Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adaboost_roc_curve.png', dpi=300)
plt.close()
print("Saved ROC Curve image as: 'adaboost_roc_curve.png'")

# Graph 2: Top 10 Feature Importances Bar Chart
top_features = importance_df.head(10).iloc[::-1]
plt.figure(figsize=(9, 6))
plt.barh(top_features['Feature'], top_features['Importance'], color='darkorchid')
plt.xlabel('Relative Importance (Weighted Gini)')
plt.title('Top 10 Features Driving Customer Churn (AdaBoost)')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('adaboost_feature_importance.png', dpi=300)
plt.close()
print("Saved Feature Importance image as: 'adaboost_feature_importance.png'")

import time
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for saving plots cleanly in terminal environments
import matplotlib.pyplot as plt
import lightgbm as lgb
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
# ==========================================
# 2. FEATURE ENGINEERING (BOOSTS ACCURACY)
# ==========================================
df['Charge_to_Total_Ratio'] = df['Monthly Charges'] / (df['Total Charges'] + 1.0)
df['Tenure_x_Monthly'] = df['Tenure Months'] * df['Monthly Charges']

service_cols = [
    'Online Security', 'Online Backup', 'Device Protection',
    'Tech Support', 'Streaming TV', 'Streaming Movies'
]
df['Active_Services_Count'] = (df[service_cols] == 2).sum(axis=1)

# Select engineered + clean original features (excluding leakage & constant columns)
feature_cols = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months',
    'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security',
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
    'Monthly Charges', 'Total Charges', 'CLTV',
    'Charge_to_Total_Ratio', 'Tenure_x_Monthly', 'Active_Services_Count'
]

X = df[feature_cols].copy()
y = df['Churn Value']

# ==========================================
# 3. PREPROCESSING FOR LIGHTGBM
# ==========================================
# Convert multiclass nominal columns to 'category' dtype.
# LightGBM handles native categorical splits directly without needing One-Hot Encoding or scaling.
categorical_cols = ['Internet Service', 'Contract', 'Payment Method']
for col in categorical_cols:
    X[col] = X[col].astype('category')

# 4. Stratified Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Initialize LightGBM Classifier
# Tuned leaf-wise constraints (num_leaves=15, min_child_samples=20) prevent overfitting
lgb_model = lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    num_leaves=15,
    max_depth=5,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1  # Suppresses non-critical tree split warnings in terminal
)

# ==========================================
# 6. COMPUTATIONAL COST: TRAINING PHASE
# ==========================================
start_train = time.perf_counter()
lgb_model.fit(X_train, y_train)
end_train = time.perf_counter()
train_time_sec = end_train - start_train

# ==========================================
# 7. COMPUTATIONAL COST: PREDICTION PHASE
# ==========================================
start_pred = time.perf_counter()
y_pred = lgb_model.predict(X_test)
y_prob = lgb_model.predict_proba(X_test)[:, 1]
end_pred = time.perf_counter()
pred_time_sec = end_pred - start_pred

# ==========================================
# 8. DETAILED MODEL EVALUATION METRICS
# ==========================================
print("\n" + "="*55)
print("          LIGHTGBM MODEL PERFORMANCE REPORT")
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

# Feature Importance Table (Split/Gain-based importance)
print("\n--- Top Predictive Features (LightGBM Split Importance) ---")
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': lgb_model.feature_importances_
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
plt.plot(fpr, tpr, color='dodgerblue', lw=2, label=f'LightGBM (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Baseline (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity / Recall)')
plt.title('LightGBM Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lightgbm_roc_curve.png', dpi=300)
plt.close()
print("Saved ROC Curve image as: 'lightgbm_roc_curve.png'")

# Graph 2: Top 10 Feature Importances Bar Chart
top_features = importance_df.head(10).iloc[::-1]
plt.figure(figsize=(9, 6))
plt.barh(top_features['Feature'], top_features['Importance'], color='royalblue')
plt.xlabel('Feature Split Importance')
plt.title('Top 10 Features Driving Customer Churn (LightGBM)')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('lightgbm_feature_importance.png', dpi=300)
plt.close()
print("Saved Feature Importance image as: 'lightgbm_feature_importance.png'")

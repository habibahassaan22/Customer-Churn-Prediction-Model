import numpy as np
import pandas as pd
import time  # For measuring computational cost
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve


# 1. Load your pre-cleaned dataset
df = pd.read_csv('cleaned_data.csv')
# # 2. Select Features and Target Variable
# Dropped spatial keys (Count, Country, State, Zip Code) to avoid numeric bias
# Dropped Churn Label and Churn Score to eliminate data leakage
feature_cols = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months', 
    'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security', 
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV', 
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method', 
    'Monthly Charges', 'Total Charges', 'CLTV'
]

X = df[feature_cols].copy()
y = df['Churn Value']

# 3. Handle Categorical Columns with Dummy/One-Hot Encoding
# Automatically converts multi-class string values into binary numeric inputs
categorical_cols = ['Internet Service', 'Contract', 'Payment Method']
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# 4. Stratified Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train the Logistic Regression Model
model = LogisticRegression(max_iter=1000, random_state=42)
# ==========================================
# MEASURING COMPUTATIONAL COST: TRAINING PHASE
# ==========================================
start_train_time = time.perf_counter()  # Highly accurate timer start
model.fit(X_train_scaled, y_train)
end_train_time = time.perf_counter()    # Timer stop
training_cost_seconds = end_train_time - start_train_time

# ==========================================
# MEASURING COMPUTATIONAL COST: PREDICTION PHASE
# ==========================================
start_pred_time = time.perf_counter()
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]
end_pred_time = time.perf_counter()
prediction_cost_seconds = end_pred_time - start_pred_time

# ==========================================
# 8. DETAILED MODEL EVALUATION METRICS
# ==========================================
print("\n" + "="*50)
print("     LOGISTIC REGRESSION PERFORMANCE REPORT")
print("="*50)

# Computational Cost Metrics First
print("\n--- ⏱️ Computational Cost Metrics ---")
print(f"Model Training Time     : {training_cost_seconds * 1000:.3f} ms")
print(f"Model Prediction Time   : {prediction_cost_seconds * 1000:.3f} ms")
print(f"Throughput Speed        : {len(X_test) / prediction_cost_seconds:.2f} rows predicted per second")

# Classification Accuracy
print("\n--- 📈 Predictive Performance ---")
print(f"Overall Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# ROC-AUC Score (Area Under Curve)
roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Performance Score: {roc_auc:.4f}")

# Confusion Matrix Breakdown
cm = confusion_matrix(y_test, y_pred)
print("\n--- 🎛️ Confusion Matrix Breakdown ---")
print(f"True Negatives  (Predicted Stayed, Actually Stayed): {cm[0][0]}")
print(f"False Positives (Predicted Churned, Actually Stayed): {cm[0][1]} [Type I Error]")
print(f"False Negatives (Predicted Stayed, Actually Churned): {cm[1][0]} [Type II Error]")
print(f"True Positives  (Predicted Churned, Actually Churned): {cm[1][1]}")

# Text Classification Report
print("\n--- 📝 Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Churned (1)']))

# Feature Importance Interpretation
print("\n--- ⚖️ Feature Risk Weights (Odds-Ratios) ---")
importance_df = pd.DataFrame({
    'Feature': X.columns, 
    'Coefficient': model.coef_[0],
    'Odds_Ratio': np.exp(model.coef_[0])
})
importance_df['Abs_Weight'] = importance_df['Coefficient'].abs()
print(importance_df.sort_values(by='Abs_Weight', ascending=False)[['Feature', 'Coefficient', 'Odds_Ratio']].to_string(index=False))


# ==========================================
# 9. VISUAL DIAGNOSTICS & EXPORTS (FIXED FOR TERMINAL)
# ==========================================
print("\n" + "="*50)
print("     VISUAL DIAGNOSTICS & EXPORTS")
print("="*50)

# Cleaned up the ASCII visualization text block
print("\n📊 Text-Based ROC Curve Trend:")
print(" True Positive Rate (Sensitivity)")
print(" ^")
print(f" 1.0 |  ** (Ideal Target Top-Left Region)")
print(f"     |    *   AUC Performance Score = {roc_auc:.4f}")
print(" 0.5 |     *")
print("     |       *")
print(" 0.0 +---------*------------> False Positive Rate")
print("     0.0      0.5      1.0")

# Save a physical file to your disk so you can check the curve visually
output_image = 'logistic_roc_curve.png'
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', label=f'Logistic Regression (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--', label='Random Baseline (AUC = 0.50)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity / Recall)')
plt.legend(loc='lower right')
plt.grid(True)

try:
    plt.savefig(output_image, dpi=300)
    print(f"\n💾 Plot Exported successfully! Saved to your workspace folder as: '{output_image}'")
except Exception as e:
    print(f"\n⚠️ Could not write image file due to a backend restriction: {e}")

plt.close() # Clean up system memory buffers




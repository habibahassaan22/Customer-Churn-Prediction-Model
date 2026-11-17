import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppresses non-critical TensorFlow C++ logs in terminal

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for saving plots cleanly in terminal environments
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve
)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

## 1. Load your pre-cleaned dataset
df = pd.read_csv('cleaned_data.csv')

# 2. Feature Selection & Data Leakage Prevention
feature_cols = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months',
    'Phone Service', 'Multiple Lines', 'Internet Service', 'Online Security',
    'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method',
    'Monthly Charges', 'Total Charges', 'CLTV'
]

X = df[feature_cols].copy()
y = df['Churn Value'].values

# 3. Preprocessing for LSTM (One-Hot Encoding + Scaling + 3D Reshaping)
categorical_cols = ['Internet Service', 'Contract', 'Payment Method']
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
X = X.fillna(0)

# Stratified Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (Mandatory for Neural Networks / LSTMs)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Reshape 2D tabular data into 3D tensor: (samples, time_steps=1, features)
n_features = X_train_scaled.shape[1]
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, n_features))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, n_features))

# 4. Build the LSTM Neural Network Architecture
lstm_model = Sequential([
    Input(shape=(1, n_features)),
    LSTM(64, activation='tanh', return_sequences=False),
    Dropout(0.3),  # Prevents overfitting on tabular snapshots
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # Binary probability output (0 to 1)
])

lstm_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Stop training early if validation loss stops improving for 5 epochs
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# ==========================================
# 5. COMPUTATIONAL COST: TRAINING PHASE
# ==========================================
print("\nTraining LSTM Neural Network...")
start_train = time.perf_counter()
history = lstm_model.fit(
    X_train_lstm, y_train,
    epochs=40,
    batch_size=32,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=0  # Keeps terminal clean; set to 1 to watch epoch-by-epoch progress
)
end_train = time.perf_counter()
train_time_sec = end_train - start_train
epochs_run = len(history.history['loss'])

# ==========================================
# 6. COMPUTATIONAL COST: PREDICTION PHASE
# ==========================================
start_pred = time.perf_counter()
y_prob = lstm_model.predict(X_test_lstm, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)
end_pred = time.perf_counter()
pred_time_sec = end_pred - start_pred

# ==========================================
# 7. DETAILED MODEL EVALUATION METRICS
# ==========================================
print("\n" + "="*55)
print("           LSTM MODEL PERFORMANCE REPORT")
print("="*55)

# Computational Cost Breakdown
print("\n--- Computational Cost Metrics ---")
print(f"Epochs Completed        : {epochs_run} (with EarlyStopping)")
print(f"Model Training Time     : {train_time_sec * 1000:.3f} ms ({train_time_sec:.4f} seconds)")
print(f"Model Prediction Time   : {pred_time_sec * 1000:.3f} ms ({pred_time_sec:.4f} seconds)")
print(f"Inference Throughput    : {len(X_test) / pred_time_sec:.2f} rows/second")

# Predictive Accuracy & Discrimination
roc_auc = roc_auc_score(y_test, y_prob)
print("\n--- Predictive Performance ---")
print(f"Overall Accuracy        : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"ROC-AUC Score           : {roc_auc:.4f}")

# Confusion Matrix Breakdown
cm = confusion_matrix(y_test, y_pred)
print("\n--- Confusion Matrix Breakdown ---")
print(f"True Negatives  (Predicted Stayed, Actually Stayed)  : {cm[0][0]}")
print(f"False Positives (Predicted Churned, Actually Stayed) : {cm[0][1]} [Type I Error]")
print(f"False Negatives (Predicted Stayed, Actually Churned) : {cm[1][0]} [Type II Error]")
print(f"True Positives  (Predicted Churned, Actually Churned): {cm[1][1]}")

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Churned (1)']))

# ==========================================
# 8. GENERATE & EXPORT EVALUATION GRAPHS
# ==========================================
print("\n" + "="*55)
print("          EXPORTING EVALUATION CHARTS")
print("="*55)

# Graph 1: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='crimson', lw=2, label=f'LSTM Network (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Baseline (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity / Recall)')
plt.title('LSTM Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lstm_roc_curve.png', dpi=300)
plt.close()
print("Saved ROC Curve image as: 'lstm_roc_curve.png'")

# Graph 2: Training & Validation Loss Curve (Neural Network Convergence Diagnostic)
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Training Loss (Binary Cross-Entropy)', color='blue', lw=2)
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange', lw=2, linestyle='--')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('LSTM Training vs. Validation Loss Convergence')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lstm_training_history.png', dpi=300)
plt.close()
print("Saved Training History image as: 'lstm_training_history.png'")

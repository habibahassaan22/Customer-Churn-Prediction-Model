import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
df = pd.read_csv('cleaned_data.csv')

# 2. Add high-signal domain features for linear separation
df['Charge_to_Total_Ratio'] = df['Monthly Charges'] / (df['Total Charges'] + 1)
df['Avg_Monthly_Spend'] = df['Total Charges'] / (df['Tenure Months'] + 1)

num_cols = [
    'Tenure Months',
    'Monthly Charges',
    'Total Charges',
    'CLTV',
    'Charge_to_Total_Ratio',
    'Avg_Monthly_Spend',
]
cat_cols = [
    'Multiple Lines',
    'Internet Service',
    'Online Security',
    'Online Backup',
    'Device Protection',
    'Tech Support',
    'Streaming TV',
    'Streaming Movies',
    'Contract',
    'Payment Method',
]
bin_cols = [
    'Gender',
    'Senior Citizen',
    'Partner',
    'Dependents',
    'Phone Service',
    'Paperless Billing',
]

X = df[num_cols + cat_cols + bin_cols]
y = df['Churn Label']

# 3. 80/20 Stratified Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols),
        ('bin', 'passthrough', bin_cols),
    ],
    remainder='drop',
)

# 4. Compare class_weight options & tune C using 5-fold Out-Of-Fold predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_oof_f1 = 0
best_config = {}

for weight in [None, 'balanced']:
    for C_val in [0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline([
            ('prep', preprocessor),
            (
                'clf',
                LogisticRegression(
                    class_weight=weight, C=C_val, max_iter=1000, random_state=42
                ),
            ),
])

        # Out-of-fold probabilities across all training rows
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method='predict_proba'
        )[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(
            y_train, oof_probs
        )
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)

        idx = np.argmax(f1_scores[:-1])
        if f1_scores[idx] > best_oof_f1:
            best_oof_f1 = f1_scores[idx]
            best_config = {
                'weight': weight,
                'C': C_val,
                'threshold': thresholds[idx],
            }

print(
    f"Best CV Config: class_weight={best_config['weight']}, C={best_config['C']}"
)
print(
    f"Optimal OOF Threshold: {best_config['threshold']:.4f} (CV F1: {best_oof_f1:.4f})"
)

# 5. Train final model on full 80% training set & evaluate on 20% Test set
final_model = Pipeline([
    ('prep', preprocessor),
    (
        'clf',
        LogisticRegression(
            class_weight=best_config['weight'],
            C=best_config['C'],
            max_iter=1000,
            random_state=42,
        ),
    ),
])
final_model.fit(X_train, y_train)
test_probs = final_model.predict_proba(X_test)[:, 1]

print(f"\n--- Test Set Results (Threshold = {best_config['threshold']:.3f}) ---")
print(
    classification_report(
        y_test, (test_probs >= best_config['threshold']).astype(int)
    )
)
print(f'Test ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}')

import pandas as pd
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve,
    classification_report
)

# Project folder
base_path = Path(__file__).resolve().parent

# Load dataset and preprocessor
df = pd.read_csv(
    base_path / "data" / "LT_Vehicle_Loan" / "train_feature_engineered.csv"
)

preprocessor = joblib.load(base_path / "preprocessor.pkl")

# Separate features and target
columns_to_drop = [
    "loan_default",
    "DisbursalDate",
    "Disbursal_Year",
    "PERFORM_CNS.SCORE.DESCRIPTION",
    "AVERAGE.ACCT.AGE",
    "CREDIT.HISTORY.LENGTH",
    "Current_pincode_ID",
    "MobileNo_Avl_Flag",
    "Aadhar_flag",
    "PAN_flag",
    "VoterID_flag",
    "Driving_flag",
    "Passport_flag",
    "branch_id",
    "supplier_id",
    "State_ID"
]

X = df.drop(columns=columns_to_drop)
y = df["loan_default"]

# Original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Preprocess training data
X_train_processed = preprocessor.transform(X_train)

# Split training data into training and validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Best parameters from Day 13
model = RandomForestClassifier(
    n_estimators=150,
    min_samples_split=20,
    min_samples_leaf=15,
    max_features="sqrt",
    max_depth=15,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\n===== TRAINING VALIDATION MODEL =====")

model.fit(X_subtrain, y_subtrain)

# Validation probabilities
y_val_prob = model.predict_proba(X_val)[:, 1]

# Calculate precision and recall at different thresholds
precision, recall, thresholds = precision_recall_curve(
    y_val,
    y_val_prob
)

# Calculate F1 score
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

# Find threshold with best F1 score
best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

# Predictions at default threshold 0.50
y_pred_default = (y_val_prob >= 0.50).astype(int)

# Predictions at optimized threshold
y_pred_optimized = (
    y_val_prob >= best_threshold
).astype(int)

print("\n===== THRESHOLD OPTIMIZATION RESULTS =====")

print("Default Threshold: 0.50")
print("Optimized Threshold:", round(best_threshold, 4))

print("\nBest Validation F1 Score:", round(f1_scores[best_index], 4))

print("\n===== DEFAULT THRESHOLD REPORT =====")
print(classification_report(y_val, y_pred_default))

print("\n===== OPTIMIZED THRESHOLD REPORT =====")
print(classification_report(y_val, y_pred_optimized))

# Save selected threshold
with open(base_path / "best_threshold.txt", "w") as file:
    file.write(str(best_threshold))

print("\nBest threshold saved successfully!")
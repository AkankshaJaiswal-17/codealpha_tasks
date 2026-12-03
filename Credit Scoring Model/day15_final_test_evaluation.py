import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Project folder
base_path = Path(__file__).resolve().parent

# Load dataset
data_path = base_path / "data" / "LT_Vehicle_Loan" / "train_feature_engineered.csv"
df = pd.read_csv(data_path)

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
    "Passport_flag"
]

X = df.drop(columns=columns_to_drop)
y = df["loan_default"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved preprocessing and model
preprocessor = joblib.load(base_path / "preprocessor.pkl")
model = joblib.load(base_path / "tuned_random_forest_model.pkl")

# Transform test data
X_test_processed = preprocessor.transform(X_test)

# Generate default probabilities
y_probability = model.predict_proba(X_test_processed)[:, 1]

# Load optimized threshold
with open(base_path / "best_threshold.txt", "r") as file:
    best_threshold = float(file.read().strip())

thresholds = {
    "Default (0.50)": 0.50,
    "Optimized": best_threshold
}

results = []

print("\n===== DAY 15: FINAL TEST EVALUATION =====")
print("Test data shape:", X_test.shape)
print("Optimized threshold:", best_threshold)

for name, threshold in thresholds.items():

    y_pred = (y_probability >= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probability)
    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Threshold": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    print(f"\n--- {name} ---")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Confusion Matrix:\n", cm)

# Save comparison
results_df = pd.DataFrame(results)
results_df.to_csv(
    base_path / "day15_final_test_results.csv",
    index=False
)

print("\nFinal test results saved successfully!")
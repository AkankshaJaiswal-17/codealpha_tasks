import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

# Project folder
base_path = Path(__file__).resolve().parent

# Load dataset and preprocessor
df = pd.read_csv(
    base_path / "data" / "LT_Vehicle_Loan" / "train_feature_engineered.csv"
)

preprocessor = joblib.load(
    base_path / "preprocessor.pkl"
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# Apply preprocessing
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed training data:", X_train_processed.shape)
print("Processed testing data:", X_test_processed.shape)

# Random Forest model
rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

# Hyperparameter search space
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [10, 12, 15],
    "min_samples_split": [10, 20, 30],
    "min_samples_leaf": [5, 10, 15],
    "max_features": ["sqrt", "log2"]
}

# Randomized Search
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=4,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("\n===== HYPERPARAMETER TUNING STARTED =====")

# Train and tune model
random_search.fit(X_train_processed, y_train)

print("\n===== TUNING COMPLETED =====")

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross-Validation ROC-AUC:")
print(round(random_search.best_score_, 4))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Get the best tuned model
best_model = random_search.best_estimator_

# Generate predictions
y_pred = best_model.predict(X_test_processed)
y_prob = best_model.predict_proba(X_test_processed)[:, 1]

print("\n===== TUNED RANDOM FOREST EVALUATION =====")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)
print("\nROC-AUC Score:", round(roc_auc, 4))

# Save tuned model
joblib.dump(
    best_model,
    base_path / "tuned_random_forest_model.pkl"
)

print("\nTuned Random Forest model saved successfully!")
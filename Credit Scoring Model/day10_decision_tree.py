import pandas as pd
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Project path
base_path = Path(__file__).parent

# Load preprocessor
preprocessor_path = base_path / "preprocessor.pkl"
preprocessor = joblib.load(preprocessor_path)

# Load dataset
data_path = (
    base_path / "data" / "LT_Vehicle_Loan"
    / "train_feature_engineered.csv"
)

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

# Apply preprocessing
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)

# Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

print("\nDecision Tree model created successfully!")

# Train Decision Tree model
print("\n===== DECISION TREE TRAINING =====")

model.fit(X_train_processed, y_train)

print("Decision Tree training completed!")

# Generate predictions
y_pred = model.predict(X_test_processed)

# Generate default probabilities
y_prob = model.predict_proba(X_test_processed)[:, 1]

print("\nPredictions generated successfully!")

print("\nFirst 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])

print("\nFirst 10 Default Probabilities:")
print(y_prob[:10].round(3))

# Model evaluation
print("\n===== DECISION TREE EVALUATION =====")

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)

print("\nROC-AUC Score:", round(roc_auc, 4))

# Save trained Decision Tree model
model_save_path = base_path / "decision_tree_model.pkl"

joblib.dump(model, model_save_path)

print("\nDecision Tree model saved successfully!")
print("Location:", model_save_path)
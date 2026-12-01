import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split

# Project folder
base_path = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(
    base_path / "data" / "LT_Vehicle_Loan" / "train_feature_engineered.csv"
)

# Load preprocessor and tuned model
preprocessor = joblib.load(base_path / "preprocessor.pkl")
model = joblib.load(base_path / "tuned_random_forest_model.pkl")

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

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Transform test data
X_test_processed = preprocessor.transform(X_test)

# Generate predictions
y_pred = model.predict(X_test_processed)
y_prob = model.predict_proba(X_test_processed)[:, 1]

# Create error analysis DataFrame
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Default_Probability": y_prob
})

# Identify prediction types
results["Error_Type"] = "Correct No Default"

results.loc[
    (results["Actual"] == 1) & (results["Predicted"] == 1),
    "Error_Type"
] = "Correct Default"

results.loc[
    (results["Actual"] == 0) & (results["Predicted"] == 1),
    "Error_Type"
] = "False Positive"

results.loc[
    (results["Actual"] == 1) & (results["Predicted"] == 0),
    "Error_Type"
] = "False Negative"

# Display error counts
print("\n===== MODEL ERROR ANALYSIS =====")
print(results["Error_Type"].value_counts())

# Calculate error percentages
print("\n===== ERROR PERCENTAGES =====")
print(
    (results["Error_Type"].value_counts(normalize=True) * 100)
    .round(2)
)

# Compare false negatives and correctly identified defaults
false_negative_count = (
    results["Error_Type"] == "False Negative"
).sum()

correct_default_count = (
    results["Error_Type"] == "Correct Default"
).sum()

print("\n===== DEFAULT PREDICTION ANALYSIS =====")
print("Missed Defaults (False Negatives):", false_negative_count)
print("Correctly Identified Defaults:", correct_default_count)

# Save aggregate error analysis
results["Error_Type"].value_counts().to_csv(
    base_path / "error_analysis_summary.csv",
    header=["Count"]
)

print("\nError analysis completed!")
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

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

# Same train-test split as Day 13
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

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default (0)", "Default (1)"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - Tuned Random Forest")
plt.tight_layout()

# Save graph
plt.savefig(
    base_path / "confusion_matrix_chart.png",
    dpi=300
)

plt.show()

print("\nConfusion Matrix visualization completed!")
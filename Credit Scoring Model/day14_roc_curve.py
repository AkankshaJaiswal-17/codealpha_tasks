import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score

base_path = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(
    base_path / "data" / "LT_Vehicle_Loan" / "train_feature_engineered.csv"
)

preprocessor = joblib.load(base_path / "preprocessor.pkl")

columns_to_drop = [
    "loan_default", "DisbursalDate", "Disbursal_Year",
    "PERFORM_CNS.SCORE.DESCRIPTION",
    "AVERAGE.ACCT.AGE", "CREDIT.HISTORY.LENGTH",
    "Current_pincode_ID", "MobileNo_Avl_Flag",
    "Aadhar_flag", "PAN_flag", "VoterID_flag",
    "Driving_flag", "Passport_flag",
    "branch_id", "supplier_id", "State_ID"
]

X = df.drop(columns=columns_to_drop)
y = df["loan_default"]

# Same original split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

X_train_processed = preprocessor.transform(X_train)

# Validation split
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train_processed, y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Tuned Random Forest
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

print("Training validation model...")
model.fit(X_subtrain, y_subtrain)

# Validation probabilities
y_val_prob = model.predict_proba(X_val)[:, 1]

# ROC values
fpr, tpr, thresholds = roc_curve(y_val, y_val_prob)
roc_auc = roc_auc_score(y_val, y_val_prob)

print("\nValidation ROC-AUC:", round(roc_auc, 4))

# Plot ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr, tpr,
    label=f"Random Forest (AUC = {roc_auc:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Baseline")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Tuned Random Forest")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    base_path / "roc_curve.png",
    dpi=300
)

plt.show()

print("\nROC Curve completed!")
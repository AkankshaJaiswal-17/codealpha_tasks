import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# Project folder path
base_path = Path(__file__).resolve().parent

# Load trained tuned model
model_path = base_path / "tuned_random_forest_model.pkl"
model = joblib.load(model_path)

# Load preprocessor
preprocessor_path = base_path / "preprocessor.pkl"
preprocessor = joblib.load(preprocessor_path)

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get feature importance
importance = model.feature_importances_

# Create DataFrame
feature_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort features
feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
print("\n===== TOP 15 IMPORTANT FEATURES =====")
print(feature_df.head(15).to_string(index=False))

# Save feature importance
feature_df.to_csv(
    base_path / "feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = feature_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 15 Important Features - Tuned Random Forest")
plt.tight_layout()

plt.savefig(
    base_path / "feature_importance_chart.png",
    dpi=300
)

plt.show()

print("\nFeature importance analysis completed!")
import pandas as pd
from pathlib import Path

# Project folder
base_path = Path(__file__).resolve().parent

# Model evaluation results
results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy": [
        56.78,
        55.29,
        57.36
    ],

    "Precision": [
        0.28,
        0.27,
        0.28
    ],

    "Recall": [
        0.64,
        0.63,
        0.64
    ],

    "F1 Score": [
        0.39,
        0.38,
        0.39
    ],

    "ROC-AUC": [
        0.6270,
        0.6084,
        0.6369
    ]
}

# Create comparison DataFrame
comparison_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(comparison_df.to_string(index=False))

# Find best model based on ROC-AUC
best_model = comparison_df.loc[
    comparison_df["ROC-AUC"].idxmax()
]

print("\n===== BEST MODEL =====")
print("Model:", best_model["Model"])
print("ROC-AUC:", best_model["ROC-AUC"])
print("Accuracy:", best_model["Accuracy"], "%")

# Save comparison
comparison_df.to_csv(
    base_path / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

import matplotlib.pyplot as plt

# Compare model performance
plt.figure(figsize=(9, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["ROC-AUC"]
)

plt.title("ROC-AUC Comparison of ML Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("ROC-AUC Score")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

# Save chart
plt.savefig(
    base_path / "model_comparison_chart.png"
)

plt.show()

print("\nComparison chart saved successfully!")
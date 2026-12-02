import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_path = Path(__file__).resolve().parent

# Load comparison results
df = pd.read_csv(base_path / "model_comparison.csv")

# Convert accuracy percentage into decimal
df["Accuracy"] = df["Accuracy"] / 100

# Metrics for comparison
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Create comparison chart
ax = df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 7),
    width=0.8
)

plt.title("Performance Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.legend(title="Evaluation Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    base_path / "final_model_comparison.png",
    dpi=300
)

plt.show()

print("\n===== FINAL MODEL COMPARISON =====")
print(df.to_string(index=False))

print("\nFinal model comparison chart saved successfully!")
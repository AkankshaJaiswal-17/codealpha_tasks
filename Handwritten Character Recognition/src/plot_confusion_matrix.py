from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

project_dir = Path(__file__).resolve().parent.parent

matrix_path = project_dir / "outputs" / "confusion_matrix.npy"
output_path = project_dir / "outputs" / "confusion_matrix.png"

matrix = np.load(matrix_path)

plt.figure(figsize=(18, 15))

sns.heatmap(
    matrix,
    cmap="Blues",
    annot=False,
    fmt="d"
)

plt.title("EMNIST Balanced - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.close()

print("Confusion matrix heatmap saved:", output_path)
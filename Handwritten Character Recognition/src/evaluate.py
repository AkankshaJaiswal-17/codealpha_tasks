import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.model import CNNModel
from src.dataset_loader import test_loader


# Project paths
project_dir = Path(__file__).resolve().parent.parent
model_path = project_dir / "models" / "emnist_cnn.pth"
output_dir = project_dir / "outputs"

output_dir.mkdir(parents=True, exist_ok=True)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load trained model
model = CNNModel(num_classes=47).to(device)

model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)

model.eval()

# Store predictions and actual labels
all_predictions = []
all_labels = []

print("Starting Model Evaluation...")
print("Device:", device)

# Evaluate model
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())


# Calculate evaluation metrics
accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

matrix = confusion_matrix(all_labels, all_predictions)

# Print results
print("\nEvaluation Results")
print("------------------")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    zero_division=0
))

# Save evaluation metrics
results = {
    "test_accuracy": accuracy,
    "precision_weighted": precision,
    "recall_weighted": recall,
    "f1_score_weighted": f1,
    "test_samples": len(all_labels)
}

results_path = output_dir / "evaluation_metrics.json"

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

# Save confusion matrix
matrix_path = output_dir / "confusion_matrix.npy"
import numpy as np
np.save(matrix_path, matrix)

print("\nEvaluation completed!")
print("Metrics saved:", results_path)
print("Confusion matrix saved:", matrix_path)
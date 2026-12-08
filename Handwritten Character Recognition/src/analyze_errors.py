from pathlib import Path

import torch
import matplotlib.pyplot as plt

from src.model import CNNModel
from src.dataset_loader import test_loader


# Project paths
project_dir = Path(__file__).resolve().parent.parent
model_path = project_dir / "models" / "emnist_cnn.pth"
output_path = project_dir / "outputs" / "misclassified_samples.png"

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

misclassified_images = []
misclassified_labels = []
predicted_labels = []

total_errors = 0

print("Analyzing misclassified samples...")

# Prediction
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        for i in range(len(labels)):

            if predictions[i].item() != labels[i].item():

                total_errors += 1

                if len(misclassified_images) < 25:
                    misclassified_images.append(
                        images[i].cpu().squeeze().numpy()
                    )

                    misclassified_labels.append(
                        labels[i].item()
                    )

                    predicted_labels.append(
                        predictions[i].item()
                    )

# Class names
class_names = test_loader.dataset.classes

# Plot samples
if misclassified_images:

    fig, axes = plt.subplots(5, 5, figsize=(12, 12))

    for i, ax in enumerate(axes.flat):

        if i < len(misclassified_images):

            ax.imshow(
                misclassified_images[i].T,
                cmap="gray"
            )

            actual = class_names[misclassified_labels[i]]
            predicted = class_names[predicted_labels[i]]

            ax.set_title(
                f"Actual: {actual}\nPredicted: {predicted}",
                fontsize=8
            )

        ax.axis("off")

    plt.suptitle("Misclassified EMNIST Samples")
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Misclassified samples:", total_errors)
    print("Sample visualization saved:", output_path)

else:
    print("No misclassified samples found.")
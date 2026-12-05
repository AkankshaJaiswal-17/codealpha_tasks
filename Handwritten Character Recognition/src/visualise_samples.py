from pathlib import Path
import matplotlib.pyplot as plt
import torchvision
from torchvision import transforms

# Dataset location
data_root = Path.home() / "AppData" / "Local" / "CodeAlphaData"

# Load EMNIST Balanced training dataset
dataset = torchvision.datasets.EMNIST(
    root=str(data_root),
    split="balanced",
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

# Display 12 random samples
fig, axes = plt.subplots(3, 4, figsize=(10, 8))

for i, ax in enumerate(axes.flat):
    image, label = dataset[i]

    ax.imshow(image.squeeze().T, cmap="gray")
    ax.set_title(f"Label: {dataset.classes[label]}")
    ax.axis("off")

plt.suptitle("EMNIST Handwritten Character Samples")
plt.tight_layout()

# Save visualization
output_dir = Path(__file__).resolve().parent.parent / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(output_dir / "emnist_samples.png")
plt.show()

print("Visualization completed!")
print("Total displayed samples: 12")
print("Saved: outputs/emnist_samples.png")
from pathlib import Path
import torchvision
from torchvision import transforms

# Store dataset outside OneDrive
data_root = (
    Path.home()
    / "AppData"
    / "Local"
    / "CodeAlphaData"
)

data_root.mkdir(parents=True, exist_ok=True)

transform = transforms.ToTensor()

print("Downloading EMNIST Balanced dataset...")
print("Dataset location:", data_root)

# Training dataset
train_dataset = torchvision.datasets.EMNIST(
    root=str(data_root),
    split="balanced",
    train=True,
    download=True,
    transform=transform
)

# Testing dataset
test_dataset = torchvision.datasets.EMNIST(
    root=str(data_root),
    split="balanced",
    train=False,
    download=True,
    transform=transform
)

print("\nDataset downloaded successfully!")
print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))
print("Number of classes:", len(train_dataset.classes))
print("Image shape:", train_dataset[0][0].shape)
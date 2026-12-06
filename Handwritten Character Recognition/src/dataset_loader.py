from pathlib import Path
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms

# Dataset location outside OneDrive
data_root = (
    Path.home()
    / "AppData"
    / "Local"
    / "CodeAlphaData"
)

# Preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda image: image.transpose(1, 2))
])

# Load training dataset
train_dataset = torchvision.datasets.EMNIST(
    root=str(data_root),
    split="balanced",
    train=True,
    download=False,
    transform=transform
)

# Load testing dataset
test_dataset = torchvision.datasets.EMNIST(
    root=str(data_root),
    split="balanced",
    train=False,
    download=False,
    transform=transform
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

if __name__ == "__main__":
    images, labels = next(iter(train_loader))

    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))
    print("Number of classes:", len(train_dataset.classes))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import CNNModel

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize model
model = CNNModel(num_classes=47).to(device)

# Define loss function
criterion = nn.CrossEntropyLoss()

# Define optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Training configuration initialized!")
print("Device:", device)
print("Loss Function: CrossEntropyLoss")
print("Optimizer: Adam")
print("Learning Rate: 0.001")
print("Number of Classes: 47")

from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import CNNModel
from src.dataset_loader import train_loader

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize model
model = CNNModel(num_classes=47).to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training settings
EPOCHS = 5

# Output directories
project_dir = Path(__file__).resolve().parent.parent
model_dir = project_dir / "models"
output_dir = project_dir / "outputs"

model_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

history = {
    "loss": [],
    "accuracy": []
}

print("Starting CNN Training...")
print("Device:", device)
print("Epochs:", EPOCHS)

# Training loop
for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track loss and accuracy
        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    history["loss"].append(epoch_loss)
    history["accuracy"].append(epoch_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Accuracy: {epoch_accuracy:.2f}%"
    )

# Save trained model
model_path = model_dir / "emnist_cnn.pth"
torch.save(model.state_dict(), model_path)

# Save training history
history_path = output_dir / "training_history.json"

with open(history_path, "w") as file:
    json.dump(history, file, indent=4)

print("\nTraining completed successfully!")
print("Model saved:", model_path)
print("Training history saved:", history_path)
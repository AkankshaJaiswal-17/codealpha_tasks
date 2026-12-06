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
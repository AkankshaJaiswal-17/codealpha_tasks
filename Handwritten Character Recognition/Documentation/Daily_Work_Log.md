Day 1 – Environment Setup & Dataset Visualization

Date: 05 December 2026

- Created project folder structure and configured Python virtual environment.
- Installed PyTorch, Torchvision and Matplotlib.
- Downloaded and verified the EMNIST Balanced dataset.
- Explored dataset dimensions (112,800 training samples, 18,800 testing samples and 47 classes).
- Visualized 12 handwritten character samples using Matplotlib.
- Corrected image orientation and saved the visualization.

Output: "outputs/emnist_samples.png"

Status: Day 1 implementation completed.

Day 2 – CNN Architecture Design

Tasks Completed:

1. Designed a Convolutional Neural Network (CNN) using PyTorch.
2. Implemented two convolutional layers with 32 and 64 filters.
3. Added ReLU activation and Max Pooling layers.
4. Implemented Flatten and Fully Connected layers.
5. Added Dropout (0.3) to reduce overfitting.
6. Configured the output layer for 47 character classes.
7. Tested the model using a dummy input of shape (1, 1, 28, 28).

Model Testing Results:

- Input Shape: "[1, 1, 28, 28]"
- Output Shape: "[1, 47]"
- Total Parameters: 426,415
- Trainable Parameters: 426,415
- Model Test: PASSED

Status: CNN architecture implemented and successfully tested.
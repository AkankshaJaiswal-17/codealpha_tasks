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

Day 3 – Data Preparation and Training Pipeline

Tasks Completed:

1. Located the existing EMNIST Balanced dataset.
2. Created "src/dataset_loader.py".
3. Applied image tensor conversion and orientation preprocessing.
4. Created training and testing DataLoaders.
5. Verified 112,800 training samples and 18,800 testing samples.
6. Verified 47 character classes.
7. Tested batch dimensions: (64, 1, 28, 28).
8. Integrated the DataLoader with the CNN model.
9. Configured CrossEntropyLoss and Adam optimizer.
10. Verified CPU training configuration.

Training Configuration:

- Batch Size: 64
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss
- Device: CPU

Status: Data preparation and training configuration completed successfully. Model training is pending.

## Day 4 – CNN Model Training and Visualization

- Implemented the CNN training loop.
- Trained the model for 5 epochs using EMNIST Balanced dataset.
- Used CrossEntropyLoss and Adam optimizer.
- Achieved 85.56% training accuracy.
- Saved trained model as emnist_cnn.pth.
- Saved training history in JSON format.
- Generated training loss and accuracy graphs.

### Training Results
- Epochs: 5
- Final Training Loss: 0.4133
- Final Training Accuracy: 85.56%

### Output Files
- models/emnist_cnn.pth
- outputs/training_history.json
- outputs/training_performance.png
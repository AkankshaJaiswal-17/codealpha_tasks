Handwritten Character Recognition using CNN

Project Overview

This project aims to recognize handwritten characters using a Convolutional Neural Network (CNN) implemented with PyTorch.

Dataset

- Dataset: EMNIST Balanced
- Training Samples: 112,800
- Testing Samples: 18,800
- Number of Classes: 47
- Image Size: 28 × 28 pixels

Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib

Project Structure

Handwritten Character Recognition/
├── data/
├── models/
├── outputs/
├── src/
├── Documentation/
└── README.md

Current Progress

- Development environment configured.
- EMNIST Balanced dataset downloaded and verified.
- Sample images visualized using Matplotlib.
- Image orientation corrected.

Project Status

In Progress 🚧

CNN Architecture

The CNN model is implemented using PyTorch.

Architecture details:

- First Convolution Layer: 1 input channel, 32 output filters.
- ReLU Activation.
- Max Pooling.
- Second Convolution Layer: 32 input channels, 64 output filters.
- ReLU Activation.
- Max Pooling.
- Flatten Layer.
- Fully Connected Layer: 128 neurons.
- Dropout: 0.3.
- Output Layer: 47 classes.

Model Testing Results

- Input Shape: (1, 1, 28, 28)
- Output Shape: (1, 47)
- Total Parameters: 426,415
- Trainable Parameters: 426,415
- Model Test: PASSED

Updated Progress

- CNN architecture implemented successfully.
- Model tested using a dummy input.
- Output dimensions verified for all 47 classes.
- Day 2 documentation completed.

Project Status

CNN architecture completed. Model training and evaluation are pending.

Day 3 – Data Preparation and Training Pipeline

Tasks Completed:

- Created "src/dataset_loader.py".
- Loaded EMNIST Balanced training and testing datasets.
- Applied image preprocessing and orientation correction.
- Created DataLoaders with batch size 64.
- Verified 112,800 training samples and 18,800 testing samples.
- Verified all 47 character classes.
- Tested CNN and DataLoader integration.
- Configured CrossEntropyLoss and Adam optimizer.

Training Configuration:

- Batch Size: 64
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss
- Device: CPU

Current Status: Data preparation and training configuration completed. Model training is pending.
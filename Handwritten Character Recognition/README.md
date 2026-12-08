Handwritten Character Recognition using CNN

Project Overview

This project focuses on recognizing handwritten characters using a Convolutional Neural Network (CNN) implemented with PyTorch.

The model is trained on the EMNIST Balanced dataset to classify handwritten digits and letters across 47 classes.

Dataset Information

- Dataset: EMNIST Balanced
- Training Samples: 112,800
- Testing Samples: 18,800
- Number of Classes: 47
- Image Size: 28 × 28 pixels
- Image Type: Grayscale

The dataset is stored locally outside OneDrive to avoid uploading large dataset files to GitHub.

Technologies Used

- Python
- PyTorch
- Torchvision
- Matplotlib
- Scikit-learn
- NumPy
- Seaborn

Project Structure

Handwritten Character Recognition/
│
├── Documentation/
│   └── Daily_Work_Log.md
│
├── outputs/
│   ├── emnist_samples.png
│   ├── training_history.json
│   ├── training_performance.png
│   ├── evaluation_metrics.json
│   ├── confusion_matrix.png
│   ├── misclassified_samples.png
│   ├── sample_prediction.png
│   └── multiple_predictions.png
│
├── src/
│   ├── download_dataset.py
│   ├── visualise_samples.py
│   ├── dataset_loader.py
│   ├── model.py
│   ├── train.py
│   ├── plot_training.py
│   ├── evaluate.py
│   ├── plot_confusion_matrix.py
│   ├── analyze_errors.py
│   ├── predict.py
│   └── test_predictions.py
│
├── .gitignore
└── README.md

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

Model Parameters

- Input Shape: (1, 1, 28, 28)
- Output Shape: (1, 47)
- Total Parameters: 426,415
- Trainable Parameters: 426,415

Training Configuration

- Batch Size: 64
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: CrossEntropyLoss
- Epochs: 5
- Device: CPU

Training Results

Epoch| Training Accuracy
1| 70.67%
2| 80.99%
3| 83.21%
4| 84.46%
5| 85.56%

Training loss decreased from 0.9488 to 0.4133.

Model Evaluation

The trained CNN model was evaluated on 18,800 test samples.

Metric| Result
Test Accuracy| 87.25%
Weighted Precision| 87.40%
Weighted Recall| 87.25%
Weighted F1-Score| 87.20%

Additional evaluation activities:

- Classification Report
- Confusion Matrix
- Confusion Matrix Heatmap
- Misclassified Sample Analysis

Prediction System

A prediction system was developed to load the trained CNN model and recognize handwritten characters.

Features:

- Predicts handwritten characters across 47 classes.
- Displays actual and predicted characters.
- Calculates prediction confidence.
- Generates prediction visualizations.
- Tests multiple samples from the test dataset.

Prediction Testing Results

- Single Sample Prediction: Correct
- Single Sample Confidence: 97.72%
- Multiple Samples Tested: 12
- Correct Predictions: 12
- Sample Accuracy: 100%

Note: The 100% result represents only the 12 selected samples, not the complete test dataset.

Visualizations

The project generates the following visualizations:

1. EMNIST Dataset Samples
2. Training Performance Graph
3. Confusion Matrix Heatmap
4. Misclassified Samples
5. Single Sample Prediction
6. Multiple Sample Predictions

All generated visualizations are stored in the "outputs/" directory.

How to Run the Project

Run commands from the project root directory.

1. Install dependencies

pip install torch torchvision matplotlib scikit-learn seaborn numpy

2. Train the model

python -m src.train

3. Evaluate the model

python -m src.evaluate

4. Generate prediction for one sample

python -m src.predict

5. Test multiple predictions

python -m src.test_predictions

The EMNIST dataset must be available at the configured local dataset path before running the scripts.

Storage and GitHub

- Source code, documentation and small output files are maintained in GitHub.
- Raw datasets, virtual environments and trained model weights are kept locally.
- Large files and unnecessary generated binaries are excluded using ".gitignore".

Project Status

Development, Training, Evaluation and Prediction System Completed.

Final testing and project submission review are in progress.

Author

CodeAlpha Machine Learning Internship Project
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

Day 4 – CNN Model Training, Evaluation and Performance Analysis

1. CNN Model Training

- Implemented a complete CNN training loop using PyTorch.
- Trained the model on the EMNIST Balanced dataset.
- Used CrossEntropyLoss as the loss function.
- Used Adam optimizer with a learning rate of 0.001.
- Completed 5 training epochs on CPU.
- Saved the trained model weights locally.

2. Training Results

Epoch| Training Loss| Training Accuracy
1| 0.9488| 70.67%
2| 0.5680| 80.99%
3| 0.4965| 83.21%
4| 0.4502| 84.46%
5| 0.4133| 85.56%

3. Training Visualization

- Generated training loss graph.
- Generated training accuracy graph.
- Saved the combined training performance visualization.

4. Model Evaluation

- Loaded the trained CNN model.
- Evaluated the model on 18,800 unseen test images.
- Calculated accuracy, weighted precision, weighted recall and weighted F1-score.
- Generated a classification report for all 47 classes.

5. Evaluation Results

Metric| Result
Test Accuracy| 87.25%
Weighted Precision| 0.8740
Weighted Recall| 0.8725
Weighted F1-Score| 0.8720
Test Samples| 18,800

6. Confusion Matrix Analysis

- Generated the confusion matrix using test predictions.
- Created a heatmap visualization.
- Analyzed correct and incorrect character classifications.

7. Misclassified Samples Analysis

- Identified incorrectly classified test samples.
- Visualized up to 25 misclassified handwritten characters.
- Displayed actual and predicted labels for comparison.

8. Files Created

Source Code:

- "src/train.py"
- "src/plot_training.py"
- "src/evaluate.py"
- "src/plot_confusion_matrix.py"
- "src/analyze_errors.py"

Model and Outputs:

- "models/emnist_cnn.pth" (stored locally)
- "outputs/training_history.json"
- "outputs/training_performance.png"
- "outputs/evaluation_metrics.json"
- "outputs/confusion_matrix.npy"
- "outputs/confusion_matrix.png"
- "outputs/misclassified_samples.png"

9. Outcome

Successfully trained and evaluated a CNN-based handwritten character recognition model using the EMNIST Balanced dataset. The model achieved 85.56% training accuracy and 87.25% test accuracy. Training performance graphs, evaluation metrics, confusion matrix and misclassified sample visualizations were generated successfully.

Day 5 – Prediction System and Multiple Sample Testing

Tasks Completed

- Created "src/predict.py" to load the trained CNN model and predict handwritten characters.
- Displayed actual character, predicted character, and prediction confidence.
- Generated a sample prediction visualization.
- Created "src/test_predictions.py" to test multiple handwritten samples.
- Tested 12 samples from the EMNIST Balanced test dataset.
- Generated a visualization comparing actual and predicted characters.

Results

- Single sample prediction: Correct (97.72% confidence).
- Multiple sample predictions: 12 out of 12 correct.
- Sample accuracy: 100%.
- Overall test accuracy from model evaluation: 87.25%.

Output Files

- "outputs/sample_prediction.png"
- "outputs/multiple_predictions.png"

Status

Prediction system and multiple-sample testing completed successfully.
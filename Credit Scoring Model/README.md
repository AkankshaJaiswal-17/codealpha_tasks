Credit Scoring Model – CodeAlpha ML Internship

Project Overview

This project focuses on predicting the likelihood of loan default using machine learning techniques. It uses historical vehicle loan data to identify patterns associated with loan repayment behaviour.

The project was developed as part of the CodeAlpha Machine Learning Internship.

Objectives

- Understand and preprocess real-world loan data.
- Perform exploratory data analysis.
- Engineer useful features.
- Train and compare multiple machine learning models.
- Evaluate model performance using classification metrics.
- Explore hyperparameter tuning and threshold optimization.

Dataset

Dataset: LT Vehicle Loan Default Prediction

Source: "Kaggle – LT Vehicle Loan Default Prediction" (https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction)

The dataset contains historical vehicle loan records with "loan_default" as the target variable.

The original dataset is not included in this repository. Download it separately and place the required file in the local data folder.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

Project Workflow

1. Data collection and exploration
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Feature selection
6. Train-test splitting
7. Logistic Regression
8. Decision Tree
9. Random Forest
10. Hyperparameter tuning
11. Feature importance analysis
12. Confusion matrix and error analysis
13. Threshold optimization
14. Precision-Recall and ROC curve analysis
15. Final test evaluation

Model Comparison

Model| Accuracy| ROC-AUC
Logistic Regression| 56.78%| 0.6270
Decision Tree| 55.29%| 0.6084
Random Forest| 57.36%| 0.6369
Tuned Random Forest| 58.60%| 0.6381

The Tuned Random Forest achieved the highest accuracy and ROC-AUC among the four compared models at the default classification threshold.

Threshold Optimization

The optimized threshold was approximately "0.4594".

On the held-out test dataset:

- Default threshold (0.50): Accuracy 58.60%, Default Recall 61.75%.
- Optimized threshold (0.4594): Accuracy 52.06%, Default Recall 73.34%.
- The optimized threshold slightly improved the F1-score.

This demonstrates the trade-off between recall and accuracy.

Repository Structure

Credit Scoring Model/
│
├── data/
│   └── LT_Vehicle_Loan/
│
├── README.md
├── model_limitations.md
├── requirements.txt
├── Daily_Work_Log.md
├── model_comparison.csv
├── best_threshold.txt
├── day13_*.py
├── day14_*.py
├── day15_*.py
└── *.png

Note: Dataset files and saved model artifacts are kept locally and are not included in the public repository.

Limitations

- Uses historical 2018 data.
- Model performance is moderate.
- False predictions are still present.
- Fairness and bias require further investigation.

For detailed limitations, see "model_limitations.md" (model_limitations.md).

Disclaimer

This project is developed for educational and internship purposes only. It is not intended to make actual loan approval or rejection decisions.

Author

Developed as part of the CodeAlpha Machine Learning Internship.
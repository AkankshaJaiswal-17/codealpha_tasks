# CodeAlpha Internship — Daily Work Log

## Day 1 — 20 November 2026
- Started Machine Learning internship.
- Set up the Python development environment.
- Installed essential ML libraries.
- Explored the assigned project tasks.

## Day 2 — 21 November 2026
- Created a sample credit scoring dataset.
- Practised Python file handling.
- Organized project files.

## Day 3 — 22 November 2026
- Practised NumPy and Pandas.
- Explored dataset operations.
- Tested Python scripts.
- Organized the credit scoring project folder.

## Day 4 — 23 November 2026
- Explored the Credit Scoring dataset.
- Identified input features and target variable.
- Practised Exploratory Data Analysis (EDA) using Pandas.
- Checked dataset shape, information and data types.
- Checked missing values and duplicate records.
- Generated descriptive statistics using describe().
- Created and executed day4_eda.py successfully.

### Key Learning
Understood the basic steps of inspecting and
understanding a dataset before model development.

Dataset Selection – Research and Decision History

1. Initial Dataset Considered: German Credit Dataset

Initially, the German Credit Dataset was considered for the Credit Scoring project.

- It contains approximately 1,000 records and 20 features.
- It is a commonly used educational dataset for credit risk classification.
- It provides an opportunity to practise classification algorithms and model evaluation.

Reason for not selecting it:

Since this internship project is being developed in an Indian context, we wanted a dataset that would be more relevant to the Indian financial and lending environment.

2. Alternative Dataset Considered: LoanTap Dataset

The LoanTap dataset was subsequently explored as another candidate.

During data inspection, we examined its columns, missing values, numerical statistics and unusual values.

However, its geographical context and data provenance need further verification before using it as the final Indian dataset.

3. Final Dataset Selection Criteria

The final dataset should:

- Have a clearly documented source.
- Be relevant to the Indian lending environment.
- Contain sufficient records and useful financial features.
- Have a clearly defined prediction target.
- Be suitable for educational machine learning experiments.

4. Learning Takeaway

Dataset selection is an important part of a machine learning project. A dataset should not be selected only because it is popular or easy to use. Its source, features, target variable and relevance to the problem must also be evaluated.

Final Dataset Candidate – L&T Vehicle Loan Default Prediction

After researching multiple datasets, L&T Vehicle Loan Default Prediction was identified as the strongest candidate for the Credit Scoring Model.

Dataset details:

- Source: Kaggle
- Original context: L&T Financial Services vehicle-loan default prediction challenge
- Records: Approximately 233,154
- Variables: 41
- Target variable: "loan_default"
- Problem type: Binary classification

Reason for selection:
The dataset focuses on predicting whether a borrower will default on the first EMI. It contains borrower information, loan details and credit-bureau history, making it relevant to the Credit Scoring internship task.

License consideration:
Kaggle displays the license as "Other (specified in description)". The available description does not clarify redistribution permissions. Therefore, dataset redistribution rights remain unverified. Raw data will not be published in the GitHub repository.

Learning outcome:
Dataset selection requires checking the prediction target, source, geographical context, feature relevance, data quality and usage permissions rather than selecting a dataset based only on its size or popularity.

Day 5 – Credit Dataset Understanding and Analysis

Project: Credit Scoring Model

Work Completed

1. Inspected the L&T Vehicle Loan Default Prediction dataset.
2. Analysed dataset dimensions, data types, missing values and duplicate records.
3. Studied numerical and categorical statistics.
4. Examined the data dictionary and classified features.
5. Investigated credit score distributions and descriptions.
6. Calculated default percentages across credit score categories.
7. Created a horizontal bar chart showing default rates by credit score description.

Key Findings

- Dataset contains 233,154 records and 41 columns.
- Target variable: "loan_default".
- Default cases: approximately 21.71%.
- Missing values: 7,661, all in "Employment.Type".
- Duplicate records: 0.
- Customers without bureau history: 116,950.
- Highest observed default rate: M-Very High Risk (30.46%).
- B-Very Low Risk had an observed default rate of approximately 13.13%.

Files Created

- "day5_inspect_lnt.py"
- "day5_quality_lnt.py"
- "day5_statistics_lnt.py"
- "feature_analysis.md"
- "credit_score_default_analysis.png"

Learning Outcomes

Learned exploratory data analysis, feature classification, target distribution analysis, group-wise default rate calculation and data visualization using Pandas and Matplotlib.

Next Step

Begin data preprocessing after completing further feature and data-quality checks.

## Day 6 - 25 Nov 2026

### Duplicate Record Analysis
- Initially, the original dataset contained 0 duplicate rows.
- After removing identifier columns, 8 duplicate feature combinations were identified (16 rows involved).
- These records were retained because different customers may have identical feature values.
- Removing them could lead to unnecessary data loss.combinations were identified (16 rows involved).

These records were retained because different customers
may have identical feature values. Removing them could
result in unnecessary data loss.

### Target Variable Analysis
- Total records: 233,154
- No Default (0): 182,543 (78.29%)
- Default (1): 50,611 (21.71%)
- Observation: The dataset has class imbalance.
- Decision: Accuracy alone will not be sufficient
  for evaluating the classification model.

  ### Day 6 – Data Preprocessing
- Handled missing Employment.Type values using Unknown.
- Converted date columns into datetime format.
- Corrected future DOB interpretations.
- Created Age feature at disbursement.
- Removed UniqueID, Employee_code_ID and Date.of.Birth.
- Checked missing values: 0 remaining.
- Identified 8 duplicate feature combinations (16 rows involved); retained them.
- Analysed target distribution and identified class imbalance.
- Saved and verified train_preprocessed.csv.
- Final dataset shape: 233154 rows × 39 columns.

Day 7 – Feature Engineering

- Identified numerical, categorical, date and duration features.
- Converted average account age into months.
- Converted credit history length into months.
- Extracted month and year from disbursal dates.
- Investigated categorical feature cardinality.
- Compared credit score values with their descriptions.
- Analysed default rates across credit-score groups.
- Created "Has_Normal_Bureau_Score" as a derived feature.
- Verified all four newly engineered features.
- Confirmed zero missing values in the new features.
- Saved the engineered dataset locally.

Dataset: 233,154 rows × 44 columns.

Day 8 – Feature Selection and Data Preprocessing

- Loaded the feature-engineered dataset containing 233,154 records and 44 columns.
- Separated independent features (X) and target variable (y).
- Removed unnecessary identifier and location-related columns from the baseline feature set.
- Identified 25 numerical and 3 categorical features.
- Performed an 80:20 stratified train-test split.
- Applied median imputation and StandardScaler to numerical features.
- Applied most-frequent imputation and OneHotEncoder to categorical features.
- Used ColumnTransformer and Pipeline for preprocessing.
- Fitted preprocessing transformations only on training data.
- Transformed training and testing datasets into 42 features.
- Saved the fitted preprocessing pipeline as "preprocessor.pkl".

Final Dataset:

- Training records: 186,523
- Testing records: 46,631
- Processed training shape: 186,523 × 42
- Processed testing shape: 46,631 × 42

Status: Feature selection and preprocessing completed.

### 9 – Logistic Regression Model Training

- Created the first classification model using Logistic Regression.
- Loaded the saved preprocessing pipeline.
- Recreated the stratified 80:20 train-test split.
- Applied the fitted preprocessing pipeline to training and testing data.
- Trained Logistic Regression with "class_weight="balanced"".
- Generated class predictions and default probabilities.
- Evaluated the model using accuracy, precision, recall, F1-score and ROC-AUC.
- Generated and analysed the confusion matrix.
- Saved the trained model as "logistic_regression_model.pkl".

Model Performance:

Metric| Score
Accuracy| 56.78%
Default Precision| 0.28
Default Recall| 0.64
Default F1-score| 0.39
ROC-AUC| 0.627

Observation:

The model identified approximately 64% of actual default cases, but its default-class precision was low at 0.28. This indicates that many non-default cases were incorrectly classified as defaults.

Conclusion: Logistic Regression established the initial baseline for comparing classification algorithms. Further model evaluation and improvement are required.

### Day 10 – Decision Tree Model Training and Evaluation

- Implemented Decision Tree Classifier using Scikit-learn.
- Applied the saved preprocessing pipeline.
- Used an 80:20 stratified train-test split.
- Configured maximum tree depth and minimum sample constraints.
- Trained the Decision Tree model.
- Generated predictions and default probabilities.
- Evaluated the model using classification metrics and confusion matrix.
- Compared its performance with Logistic Regression.
- Saved the trained model as "decision_tree_model.pkl".

Decision Tree Performance:

Metric| Score
Accuracy| 55.29%
Default Precision| 0.27
Default Recall| 0.63
Default F1-score| 0.38
ROC-AUC| 0.6084

Observation: Logistic Regression performed slightly better than Decision Tree across the evaluated metrics. The Decision Tree model did not improve the initial baseline.

Status: Decision Tree training and evaluation completed.

### Day 11 – Random Forest Model

- Loaded the preprocessed training dataset.
- Reused the existing preprocessing pipeline.
- Trained a Random Forest classifier.
- Generated predictions and default probabilities.
- Evaluated the model using accuracy, precision, recall and F1-score.
- Calculated the ROC-AUC score.
- Compared results with Logistic Regression and Decision Tree.

**Results:**
- Accuracy: 57.36%
- Default Precision: 0.28
- Default Recall: 0.64
- Default F1-score: 0.39
- ROC-AUC: 0.6369

**Observation:** Random Forest achieved the highest accuracy and ROC-AUC among the three baseline models.

### Day 12 – Model Comparison and Performance Analysis

- Compared Logistic Regression, Decision Tree and Random Forest.
- Created a model comparison DataFrame.
- Evaluated accuracy, precision, recall, F1-score and ROC-AUC.
- Identified Random Forest as the best-performing baseline model.
- Saved model comparison results in CSV format.
- Created a ROC-AUC comparison chart.

**Observation:** Random Forest achieved the highest ROC-AUC score of 0.6369 and accuracy of 57.36% among the three baseline models.

### Day 13 – Random Forest Hyperparameter Tuning

- Implemented RandomizedSearchCV.
- Tested 4 hyperparameter configurations using 3-fold cross-validation.
- Selected the best Random Forest configuration.
- Evaluated the tuned model on the test dataset.
- Compared tuned results with the baseline model.
- Saved the tuned model as tuned_random_forest_model.pkl.

**Best Parameters:**
- n_estimators: 150
- max_depth: 15
- min_samples_split: 20
- min_samples_leaf: 15
- max_features: sqrt

**Cross-Validation ROC-AUC:** 0.6411

**Test Results:**
- Accuracy: 58.60%
- Default Precision: 0.29
- Default Recall: 0.62
- Default F1-score: 0.39
- ROC-AUC: 0.6381

**Observation:** The tuned Random Forest showed a modest improvement over the baseline model in accuracy and ROC-AUC. Further improvement is required.

Additional Tasks – Day 13

1. Feature Importance Analysis

- Analyzed the importance of features using the tuned Random Forest model.
- Identified the top 15 important features.
- LTV, Disbursed Amount and PERFORM_CNS.SCORE were the top 3 features.
- Generated and saved the feature importance chart.

2. Confusion Matrix Visualization

- Created a visual confusion matrix for the tuned Random Forest model.
- True Negative: 21,078
- False Positive: 15,431
- False Negative: 3,872
- True Positive: 6,250

3. Model Error Analysis

- Analyzed correct and incorrect model predictions.
- Correct No Default: 21,078 (45.20%)
- False Positive: 15,431 (33.09%)
- Correct Default: 6,250 (13.40%)
- False Negative: 3,872 (8.30%)
- Observed that the model still misses some actual loan default cases.

Files Generated:

- "feature_importance.csv"
- "feature_importance_chart.png"
- "confusion_matrix_chart.png"
- "error_analysis_summary.csv"

Day 13 Outcome:

Completed hyperparameter tuning, feature importance analysis, confusion matrix visualization and model error analysis. The tuned Random Forest model achieved 58.60% accuracy and 0.6381 ROC-AUC on the test dataset.

### Day 14 – Final Model Comparison

Compared four machine learning models: Logistic Regression, Decision Tree, Random Forest, and Tuned Random Forest.

The Tuned Random Forest achieved the highest accuracy of 58.60% and ROC-AUC of 0.6381.

Although tuning improved accuracy and ROC-AUC, the default class recall decreased slightly from 0.64 to 0.62 compared with the baseline Random Forest.

Conclusion: Tuned Random Forest was selected as the best overall candidate based on the comparison metrics. However, its performance remains moderate and further improvement is possible.

The final comparison chart was saved as "final_model_comparison.png".

### Day 15 – Final Test Evaluation

Evaluated the Tuned Random Forest model on the held-out test dataset using the default threshold (0.50) and optimized threshold (0.4594).

The default threshold achieved 58.60% accuracy and 61.75% recall for the default class. The optimized threshold increased recall to 73.34% and slightly improved the F1-score to 0.3991, but accuracy decreased to 52.06%.

The ROC-AUC remained 0.6381 for both thresholds. The results demonstrate a trade-off between identifying more potential defaults and reducing false positive predictions.

Final test results were saved in "day15_final_test_results.csv".

## Daily Learning
More updates will be added as the internship progresses.
Model Limitations and Fairness

1. Dataset Limitations

- The model uses historical vehicle loan data from 2018.
- Historical patterns may not represent current lending conditions.
- The dataset may not cover all types of borrowers.

2. Model Performance

- The best model achieved 58.60% accuracy at the default threshold.
- The ROC-AUC score was 0.6381.
- Model performance is moderate and needs further improvement.
- False positive and false negative predictions are still present.

3. Threshold Limitations

- Changing the classification threshold affects precision, recall and accuracy.
- The optimized threshold improves recall but also increases false positives.

4. Fairness and Ethical Considerations

- Features such as age and credit history may introduce fairness concerns.
- The model has not undergone a complete fairness or bias audit.
- Predictions should not be used as the sole basis for real loan approval or rejection.

5. Future Improvements

- Use more recent and diverse datasets.
- Perform fairness and bias testing.
- Improve feature selection and model performance.
- Use cross-validation pipelines to reduce preprocessing leakage.
- Evaluate the model on additional unseen datasets.

Conclusion

This project is an educational machine learning prototype. It demonstrates credit risk prediction but is not suitable for real-world lending decisions without further validation, fairness testing and improvement.
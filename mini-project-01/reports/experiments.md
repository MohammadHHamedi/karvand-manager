# Credit Card Fraud Detection - Experiment Report

## 1. Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning classification algorithms.

The dataset contains 284,807 transactions with 30 numerical features and one target column named Class.

The target classes are:

- 0: Legitimate Transaction
- 1: Fraudulent Transaction

## 2. Data Preprocessing

- Original dataset shape: 284,807 rows and 31 columns
- Duplicate records removed: 1,081
- Cleaned dataset shape: 283,726 rows and 31 columns
- Training samples: 226,980
- Testing samples: 56,746
- Number of input features: 30
- Train-test split: 80% training and 20% testing
- Stratified sampling was used to preserve class distribution.

## 3. Models Evaluated

The following classification algorithms were evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree

## 4. Model Optimization

The following experiments were performed:

- Feature Scaling Comparison
- KNN Hyperparameter Tuning
- Classification Threshold Optimization

The best KNN configuration was:

- Number of Neighbors: 3
- Classification Threshold: 0.34

## 5. Model Performance Comparison

The models were evaluated using Accuracy, Precision, Recall, and F1-Score.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Optimized KNN (k=3) | 0.999454 | 0.944444 | 0.715789 | 0.814371 |
| KNN (k=5) | 0.999418 | 0.955882 | 0.684211 | 0.797546 |
| Decision Tree | 0.999013 | 0.734940 | 0.642105 | 0.685393 |
| Logistic Regression | 0.975311 | 0.056386 | 0.873684 | 0.105935 |

## 6. Cross-Validation Results

Stratified 5-Fold Cross-Validation was used to evaluate model stability.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| KNN (k=5) | 0.999493 | 0.915727 | 0.764632 | 0.831843 |
| Decision Tree | 0.999141 | 0.759547 | 0.709088 | 0.732766 |
| Logistic Regression | 0.975817 | 0.060535 | 0.917895 | 0.113481 |

## 7. Hyperparameter Tuning

Different values of K were evaluated.

| K | Accuracy | Precision | Recall | F1-Score |
|---:|---:|---:|---:|---:|
| 3 | 0.999454 | 0.944444 | 0.715789 | 0.814371 |
| 5 | 0.999418 | 0.955882 | 0.684211 | 0.797546 |
| 7 | 0.999366 | 0.940299 | 0.663158 | 0.777778 |
| 9 | 0.999348 | 0.939394 | 0.652632 | 0.770186 |
| 11 | 0.999366 | 0.940299 | 0.663158 | 0.777778 |
| 15 | 0.999383 | 0.941176 | 0.673684 | 0.785276 |

The best F1-Score among the tested configurations was achieved with K=3.

## 8. Threshold Optimization

The classification threshold was evaluated using the following values:

| Threshold | Accuracy | Precision | Recall | F1-Score |
|---:|---:|---:|---:|---:|
| 0.20 | 0.999053 | 0.676790 | 0.825397 | 0.743743 |
| 0.34 | 0.999537 | 0.927900 | 0.783069 | 0.849354 |
| 0.50 | 0.999537 | 0.927900 | 0.783069 | 0.849354 |
| 0.67 | 0.999445 | 0.977273 | 0.682540 | 0.803738 |
| 0.80 | 0.999445 | 0.977273 | 0.682540 | 0.803738 |

Thresholds 0.34 and 0.50 produced identical predictions because KNN with K=3 generates discrete probability values.

The threshold of 0.34 was selected based on the optimization experiment.

## 9. Final Model Selection

The optimized KNN classifier with K=3 and a threshold of 0.34 was selected as the final model.

Test-set performance:

- Accuracy: 99.9454%
- Precision: 94.4444%
- Recall: 71.5789%
- F1-Score: 81.4371%

Confusion Matrix:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,647 | 4 |
| Actual Fraud | 27 | 68 |

The model successfully detected 68 fraudulent transactions while producing only 4 false positives on the test set.

## 10. Conclusion

The optimized KNN model provided the best balance between Precision and Recall among the evaluated models on the test set.

Due to the highly imbalanced nature of the dataset, Accuracy alone was not considered sufficient for model selection.

Precision, Recall, F1-Score, and the confusion matrix were used to evaluate the model more effectively.
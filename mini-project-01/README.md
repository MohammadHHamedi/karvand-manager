# Credit Card Fraud Detection

## 1. Project Overview

This project implements a Machine Learning pipeline for detecting fraudulent credit card transactions.

The main objective is to identify suspicious transactions while minimizing false positive predictions.

The project uses the Credit Card Fraud Detection dataset and evaluates multiple classification algorithms.

## 2. Dataset

The dataset contains:

- 284,807 original transactions
- 30 numerical input features
- 1 target column (`Class`)

Target classes:

- `0`: Legitimate transaction
- `1`: Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the original data.

## 3. Machine Learning Models

The following algorithms were implemented and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

The final selected model is:

- Algorithm: K-Nearest Neighbors
- Number of Neighbors: 3
- Classification Threshold: 0.34

## 4. Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 99.9454% |
| Precision | 94.4444% |
| Recall | 71.5789% |
| F1-Score | 81.4371% |

These results were obtained on the independent test set.

## 5. Project Structure

```text
mini-project-01/
├── README.md
├── requirements.txt
├── data/
│   ├── creditcard.csv
│   └── processed/
├── models/
│   ├── model.pkl
│   └── scaler.pkl
├── notebooks/
│   └── fraud_detection.ipynb
├── reports/
│   ├── experiments.md
│   └── prediction_results.csv
└── src/
    ├── data_prep.py
    ├── train.py
    └── predict.py
```

## 6. Installation

Clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
```

## 7. Data Preparation

Run the following command from the repository root:

```bash
python mini-project-01/src/data_prep.py
```

This script cleans the dataset, removes duplicate records, and splits the data into training and testing sets.

## 8. Model Training

Run:

```bash
python mini-project-01/src/train.py
```

The trained model and scaler will be saved in the `models/` directory.

## 9. Making Predictions

The prediction script supports JSON and CSV input files.

Example:

```bash
python mini-project-01/src/predict.py mini-project-01/test_transaction.json
```

To specify an output file:

```bash
python mini-project-01/src/predict.py mini-project-01/test_transaction.json -o mini-project-01/prediction_output.json
```

The JSON prediction output includes:

- Prediction label
- Class ID
- Fraud probability
- Classification threshold
- Execution status

## 10. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 11. Author

Mohammad H Hamedi
Credit Card Fraud Detection Pipeline

1. Problem Description

Business Scenario

Credit card fraud is a major problem in financial systems. Detecting fraudulent transactions is important to protect customers and reduce financial losses.

The goal of this project is to build a machine learning pipeline that classifies credit card transactions into two categories:

- Class 0: Legitimate Transaction
- Class 1: Fraudulent Transaction

Dataset

The dataset is the Credit Card Fraud Detection dataset.

Source: "Kaggle - Credit Card Fraud Detection" (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains transaction information, including:

- Time
- V1 to V28
- Amount
- Class (Target Variable)

The project focuses on building a reusable and reliable machine learning pipeline.

2. Data Analysis

Dataset Overview

- Original dataset shape: 284,807 rows and 31 columns.
- Number of features: 30
- Target variable: Class
- Missing values: 0
- Duplicate rows: 1,081

Class Distribution

Original class distribution:

Class| Transactions
Legitimate (0)| 284,315
Fraudulent (1)| 492

Fraudulent transactions represent approximately 0.17% of the original dataset.

Data Cleaning

A total of 1,081 duplicate rows were removed.

After cleaning:

- Clean dataset shape: 283,726 rows and 31 columns.
- Legitimate transactions: 283,253
- Fraudulent transactions: 473

Data Preprocessing

The following preprocessing steps were performed:

1. Removed duplicate records.
2. Separated features and target variable.
3. Split the dataset into training and testing sets.
4. Used stratified sampling to preserve class distribution.
5. Applied StandardScaler to numerical features.

The dataset was divided into:

- Training set: 80%
- Testing set: 20%

Dataset| Samples
Training set| 226,980
Testing set| 56,746

To prevent data leakage, the scaler was fitted only on the training data and then applied to the testing data.

3. Initial Hypothesis

Before training the machine learning models, the following hypotheses were defined:

Hypothesis 1: Logistic Regression

Logistic Regression would provide a useful baseline model. However, its ability to detect fraudulent transactions might be limited by the highly imbalanced dataset.

Hypothesis 2: K-Nearest Neighbors (KNN)

KNN performance would be strongly affected by feature scaling because it uses distance calculations to classify samples.

Hypothesis 3: Decision Tree

Decision Tree would be able to capture nonlinear patterns in transaction data. However, it might suffer from overfitting if its depth was not controlled.

Hypothesis 4: Neural Network

A simple Multi-Layer Perceptron (MLP) might learn complex patterns in transaction data. However, class imbalance could affect its predictions and require class weighting and threshold optimization.

Hypothesis 5: Evaluation Metrics

Recall, Precision, and F1-Score would be more informative than Accuracy alone for evaluating fraud detection performance.

Hypothesis 6: Class Imbalance

A model that predicts every transaction as legitimate might achieve very high accuracy while failing to detect fraudulent transactions.

Questions to Investigate

- Which model provides the best fraud detection performance?
- Which evaluation metric is most informative for this problem?
- How does feature scaling affect KNN performance?
- Does the Decision Tree suffer from overfitting?
- How does a Neural Network perform with class weighting?
- What is the trade-off between detecting more fraud cases and generating false alarms?

4. Model Comparison

Three required machine learning models were trained and evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree

A fourth model, a PyTorch-based Multi-Layer Perceptron (MLP), was implemented as a bonus model.

Test Set Results

Model| Accuracy| Precision| Recall| F1-Score
Logistic Regression| 0.9991| 0.8462| 0.5789| 0.6875
KNN (K=1)| 0.9993| 0.8293| 0.7158| 0.7684
Decision Tree| 0.9990| 0.7204| 0.7053| 0.7128
Neural Network (MLP)| 0.9992| 0.7282| 0.7895| 0.7576

The Neural Network results were obtained after selecting a classification threshold of 0.95 using a separate validation dataset.

Confusion Matrices

The confusion matrices use the following format:

"[[True Negatives, False Positives], [False Negatives, True Positives]]"

Logistic Regression

[[56641, 10],
 [   40, 55]]

KNN (K=1)

[[56637, 14],
 [   27, 68]]

Decision Tree

[[56625, 26],
 [   28, 67]]

Neural Network (MLP)

[[56623, 28],
 [   20, 75]]

Cross-Validation

A 5-Fold Stratified Cross-Validation was performed using the training dataset for the three required models.

Model| Mean Precision| Mean Recall| Mean F1-Score
Logistic Regression| 0.8633| 0.6056| 0.7096
KNN (K=1)| 0.8882| 0.7910| 0.8359
Decision Tree| 0.7583| 0.7431| 0.7495

KNN (K=1) achieved the highest mean F1-Score among the three required models.

The Neural Network was evaluated separately using a validation split for threshold selection and a final evaluation on the test dataset.

Evaluation Conclusion

Accuracy alone is not sufficient for fraud detection because the dataset contains very few fraudulent transactions.

- Precision measures how many predicted fraud cases are actually fraudulent.
- Recall measures how many actual fraudulent transactions are detected.
- F1-Score provides a balance between Precision and Recall.

The results show that KNN provides the strongest overall balance based on F1-Score and cross-validation performance.

The Neural Network achieved higher Recall than KNN, detecting more fraudulent transactions, but it also generated more false alarms.

5. Scaling Experiment

The KNN model was evaluated using both scaled and unscaled features.

The experiment used the selected KNN configuration (K=1).

Metric| With Scaling| Without Scaling
Precision| 0.8293| 0.4242
Recall| 0.7158| 0.1474
F1-Score| 0.7684| 0.2188

Without scaling, KNN detected only 14 out of 95 fraudulent transactions.

Scaling makes numerical features comparable and prevents features with larger numerical ranges from dominating distance calculations.

Decision Trees are generally less sensitive to feature scaling because they use feature-based splitting rules rather than distance calculations.

Conclusion: Feature scaling significantly improves KNN performance on this dataset.

6. Hyperparameter Experiment

KNN was evaluated using three different values of K: 1, 5, and 20.

The experiment used 5-Fold Stratified Cross-Validation on the training dataset.

K| Mean Precision| Mean Recall| Mean F1-Score
1| 0.8882| 0.7910| 0.8359
5| 0.9157| 0.7646| 0.8318
20| 0.8533| 0.7514| 0.7974

K=1 achieved the highest Recall and F1-Score.

K=5 achieved the highest Precision.

K=20 did not improve the F1-Score compared to the other configurations.

Conclusion: K=1 was selected because it achieved the highest mean F1-Score in cross-validation, while K=5 provided higher Precision.

Classification Threshold Experiment

Logistic Regression was evaluated using three classification thresholds: 0.3, 0.5, and 0.7.

Out-of-fold probability predictions were generated using 5-Fold Cross-Validation on the training dataset.

Threshold| Precision| Recall| F1-Score
0.3| 0.8089| 0.6720| 0.7341
0.5| 0.8609| 0.6058| 0.7112
0.7| 0.8787| 0.5556| 0.6807

Reducing the threshold increased Recall because more transactions were classified as potentially fraudulent.

Increasing the threshold increased Precision but reduced Recall because the model became more conservative.

Conclusion: A threshold of 0.3 achieved the highest Recall and F1-Score in the Logistic Regression threshold experiment.

This threshold experiment was conducted separately from the final KNN model selection.

Decision Tree Overfitting Analysis

The Decision Tree was also evaluated by comparing its training and cross-validation F1-Scores.

Metric| F1-Score
Mean Training F1-Score| 1.0000
Mean Validation F1-Score| 0.7495
Difference| 0.2505

The Decision Tree achieved a perfect training F1-Score but a considerably lower validation F1-Score.

This gap indicates that the model may be overfitting the training data and may not generalize as well to unseen transactions.

Neural Network and Threshold Optimization (Bonus)

A simple Multi-Layer Perceptron (MLP) was implemented using PyTorch.

The network architecture contains:

- Input layer with 30 features.
- Hidden layer with 64 neurons and ReLU activation.
- Dropout layer with a rate of 0.3.
- Hidden layer with 32 neurons and ReLU activation.
- Dropout layer with a rate of 0.2.
- Output layer with one neuron.

To handle class imbalance, the network used "BCEWithLogitsLoss" with a positive class weight calculated from the training data.

The initial Neural Network model used a threshold of 0.5. It achieved high Recall but very low Precision, indicating too many false positive predictions.

To improve the balance between Precision and Recall, threshold optimization was performed using a separate validation split from the training dataset.

The threshold was selected by maximizing the validation F1-Score.

Selected Threshold: 0.95

Validation results at the selected threshold:

Metric| Value
Precision| 0.6907
Recall| 0.8816
F1-Score| 0.7746

Final test results:

Metric| Value
Accuracy| 0.9992
Precision| 0.7282
Recall| 0.7895
F1-Score| 0.7576

Confusion Matrix:

[[56623, 28],
 [   20, 75]]

The Neural Network detected 75 out of 95 fraudulent transactions while generating 28 false positive predictions.

Conclusion: Threshold optimization significantly improved the Neural Network's Precision and F1-Score compared to its initial threshold of 0.5. The model achieved higher Recall than KNN, but its final F1-Score remained slightly lower.

7. Final Model Selection

Based on the experimental results, K-Nearest Neighbors with K=1 was selected as the final model.

Reasons for Selection

- It achieved the highest F1-Score among the four models on the test dataset.
- It achieved the highest mean F1-Score among the three required models in 5-Fold Stratified Cross-Validation.
- It achieved a strong balance between Precision and Recall.
- It detected 68 out of 95 fraudulent transactions in the test dataset.
- Its overall performance was more balanced than the Neural Network according to F1-Score.

The Neural Network remains a useful alternative when higher fraud detection Recall is preferred, despite generating more false alarms.

Final Model Configuration

- Model: K-Nearest Neighbors
- Number of Neighbors: 1
- Classification Threshold: 0.5

Final Performance

Metric| Value
Accuracy| 0.9993
Precision| 0.8293
Recall| 0.7158
F1-Score| 0.7684

The selected model is suitable as a baseline fraud detection system. Further improvements could focus on increasing fraud detection while maintaining an acceptable false alarm rate.

8. How to Run the Project

This project can be run on Windows, macOS, and Linux.

8.1. Prerequisites

Before running the project, make sure you have:

- Python 3 installed.
- Git installed (if you are cloning the repository).
- An internet connection for installing the required Python packages.

Python 3.10 or newer is recommended.

Check your Python installation:

Windows (PowerShell or Command Prompt):

py --version

If the "py" command is not available, try:

python --version

macOS / Linux (Terminal):

python3 --version

8.2. Get the Project

If you have not downloaded the project yet, clone the repository and enter its folder:

git clone <repository-url>
cd <repository-folder>

If you already have the project on your computer, open a terminal in the project root folder (the folder containing "mini-project-01").

8.3. Create a Virtual Environment

Using a virtual environment keeps this project's dependencies separate from other Python projects.

Windows (PowerShell or Command Prompt):

py -3 -m venv .venv

If "py" is not available:

python -m venv .venv

macOS / Linux:

python3 -m venv .venv

8.4. Activate the Virtual Environment

Windows — PowerShell:

.venv\Scripts\Activate.ps1

If PowerShell blocks activation because of the execution policy, run this command for the current terminal session and then activate the environment again:

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1

Windows — Command Prompt (CMD):

.venv\Scripts\activate.bat

macOS / Linux:

source .venv/bin/activate

After activation, the terminal usually displays "(.venv)" at the beginning of the command prompt.

8.5. Install Dependencies

Run this command from the project root folder:

python -m pip install --upgrade pip
python -m pip install -r mini-project-01/requirements.txt

Using "python -m pip" ensures that packages are installed into the active virtual environment.

8.6. Prepare the Dataset

Run the data preparation script from the project root folder:

python mini-project-01/src/data_prep.py

The project uses the Credit Card Fraud Detection dataset. If the script requires the dataset to be downloaded or placed manually, follow the dataset path/configuration used by "data_prep.py".

Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

8.7. Train the Required Machine Learning Models

Run:

python mini-project-01/src/train.py

This script evaluates the three required models and their experiments, then saves the final KNN model, scaler, and classification threshold.

8.8. Train the Bonus Neural Network

To train the PyTorch-based Neural Network, run:

python mini-project-01/src/train_mlp.py

This script trains the Neural Network, performs threshold optimization using validation data, evaluates the final model on the test dataset, and saves the trained model and scaler.

8.9. Run Prediction

After training, run:

python mini-project-01/src/predict.py

Enter a transaction as JSON containing all 30 input features when prompted.

The prediction script returns:

- Prediction result
- Class ID
- Fraud probability
- Classification threshold
- Execution status

8.10. Saved Model Files

The trained model files are saved in:

mini-project-01/
└── models/
    ├── model.pkl
    ├── scaler.pkl
    ├── threshold.pkl
    ├── mlp_model.pth
    └── mlp_scaler.pkl

The KNN model is the final model used by the prediction script. The Neural Network is saved separately as a bonus model.

8.11. Deactivate the Virtual Environment

When you finish, you can leave the virtual environment by running:

deactivate

This command is the same on Windows, macOS, and Linux.

8.12. Troubleshooting

- "python" is not recognized (Windows): Install Python and make sure it is added to PATH. You can also try using "py" instead of "python".
- "python3" is not found (macOS / Linux): Install Python 3 using the package manager or installer for your operating system.
- Permission error when activating in PowerShell: Use the temporary execution-policy command shown in Section 8.4.
- A package is missing: Make sure the virtual environment is activated, then run the dependency installation command in Section 8.5 again.
- A script cannot find a file: Run commands from the project root folder and check that the dataset and required project files are in the locations expected by the scripts.

9. Reflection

1. Why can Accuracy be misleading in fraud detection?

Because fraudulent transactions represent a very small percentage of the dataset.

A model that predicts every transaction as legitimate could achieve very high Accuracy while detecting no fraudulent transactions.

Therefore, Precision, Recall, and F1-Score are more informative metrics.

2. What is the trade-off between detecting more fraud cases and generating false alarms?

Increasing Recall helps detect more fraudulent transactions, but it can also increase False Positives.

False Positives may cause legitimate transactions to be incorrectly flagged.

A fraud detection system should balance fraud detection performance with the number of false alarms.

The comparison between KNN and the Neural Network demonstrates this trade-off.

3. If one additional week were available, what would be improved?

The following improvements could be explored:

- Handling class imbalance using techniques such as SMOTE or class weighting.
- Testing additional machine learning models.
- Performing more extensive hyperparameter tuning.
- Optimizing the classification threshold for different business requirements.
- Improving the prediction pipeline and testing it with more transaction examples.
- Exploring additional Neural Network architectures and training configurations.

Final Conclusion

This project demonstrated the complete machine learning workflow, from data preparation and exploratory analysis to model training, evaluation, experimentation, model selection, and prediction.

KNN with K=5 was selected as the final model based on its test performance and cross-validation results.

A PyTorch-based Neural Network was also implemented as a bonus model. Threshold optimization improved its performance and demonstrated the trade-off between fraud detection and false alarms.

The project highlighted the importance of class imbalance, feature scaling, hyperparameter selection, threshold adjustment, evaluation metrics, and avoiding data leakage.
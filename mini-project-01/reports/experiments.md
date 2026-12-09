Machine Learning Experiments

Experiment 1: Effect of Feature Scaling

The KNN model was evaluated using both scaled and unscaled features.

The experiment used K=1 and the same training and testing split.

Metric| With Scaling| Without Scaling
Precision| 0.8293| 0.4242
Recall| 0.7158| 0.1474
F1-Score| 0.7684| 0.2188

The results show that feature scaling has a significant impact on KNN performance.

Without scaling, KNN detected only 14 out of 95 fraudulent transactions.

Scaling makes numerical features comparable and prevents features with larger numerical ranges from dominating distance calculations.

Decision Trees are generally less sensitive to feature scaling because they use feature-based splitting rules rather than distance calculations.

Conclusion: Feature scaling significantly improves KNN performance on this dataset.

Experiment 2: KNN Hyperparameter Analysis

The KNN model was evaluated using three different values of K: 1, 5, and 20.

A 5-Fold Stratified Cross-Validation was performed using the training dataset. A StandardScaler was fitted separately within each fold using a Pipeline to prevent data leakage.

K| Mean Precision| Mean Recall| Mean F1-Score
1| 0.8882| 0.7910| 0.8359
5| 0.9157| 0.7646| 0.8318
20| 0.8533| 0.7514| 0.7974

K=1 achieved the highest mean Recall and F1-Score.

K=5 achieved the highest mean Precision.

K=20 did not improve the F1-Score compared to the other configurations.

Conclusion: K=1 was selected because it achieved the highest mean F1-Score in cross-validation. K=5 provided higher Precision, but K=1 offered a stronger balance according to the F1-Score.

Experiment 3: Classification Threshold Analysis

The Logistic Regression model was evaluated using three different classification thresholds: 0.3, 0.5, and 0.7.

Out-of-fold probability predictions were generated using 5-Fold Stratified Cross-Validation on the training dataset. This approach ensures that each training sample receives a prediction from a model that was not trained on that sample.

Threshold| Precision| Recall| F1-Score
0.3| 0.8089| 0.6720| 0.7341
0.5| 0.8609| 0.6058| 0.7112
0.7| 0.8787| 0.5556| 0.6807

Reducing the threshold from 0.5 to 0.3 increased Recall because more transactions were classified as potentially fraudulent.

However, this also reduced Precision, meaning more legitimate transactions were incorrectly flagged as fraudulent.

Increasing the threshold to 0.7 increased Precision but reduced Recall because the model became more conservative when identifying fraudulent transactions.

Conclusion: A threshold of 0.3 achieved the highest Recall and F1-Score in this Logistic Regression experiment.

This experiment was conducted separately from the final KNN model selection. The final KNN model uses a classification threshold of 0.5.

Experiment 4: Decision Tree Overfitting Analysis

The Decision Tree model was evaluated by comparing its training F1-Score with its cross-validation F1-Score.

Metric| F1-Score
Mean Training F1-Score| 1.0000
Mean Validation F1-Score| 0.7495
Difference| 0.2505

The Decision Tree achieved a perfect F1-Score on the training folds, but its validation F1-Score was considerably lower.

This difference indicates that the model may be overfitting the training data and may not generalize as well to unseen transactions.

Conclusion: The Decision Tree shows signs of overfitting. Further experiments with parameters such as "max_depth" and "min_samples_leaf" could help improve its generalization performance.

Experiment 5: Neural Network Training and Threshold Optimization

A simple Multi-Layer Perceptron (MLP) was implemented using PyTorch as an additional model.

The network architecture consists of:

- Input layer with 30 features.
- First hidden layer with 64 neurons and ReLU activation.
- Dropout layer with a rate of 0.3.
- Second hidden layer with 32 neurons and ReLU activation.
- Dropout layer with a rate of 0.2.
- Output layer with one neuron.

The model was trained using the Adam optimizer and "BCEWithLogitsLoss".

Because the dataset is highly imbalanced, a positive class weight was used in the loss function to give more importance to fraudulent transactions.

Initial Threshold Evaluation

The initial evaluation used a classification threshold of 0.5.

Metric| Score
Accuracy| 0.9833
Precision| 0.0821
Recall| 0.8842
F1-Score| 0.1503

Confusion Matrix:

| Predicted Legitimate| Predicted Fraud
Actual Legitimate| 55712| 939
Actual Fraud| 11| 84

The model achieved high Recall, but it also produced many false positives. This reduced its Precision and F1-Score.

Threshold Optimization

To improve the balance between Precision and Recall, the classification threshold was optimized using a validation dataset created from the training data.

The validation data was not used to train the model, and the test dataset was not used for threshold selection.

Thresholds from 0.05 to 0.95 were evaluated in increments of 0.05. The threshold with the highest validation F1-Score was selected.

Metric| Validation Result
Best Threshold| 0.95
Precision| 0.6907
Recall| 0.8816
F1-Score| 0.7746

After selecting the threshold, the model was retrained using the complete training dataset and evaluated on the test dataset.

Final Test Results

Metric| Score
Accuracy| 0.9992
Precision| 0.7282
Recall| 0.7895
F1-Score| 0.7576

Confusion Matrix:

| Predicted Legitimate| Predicted Fraud
Actual Legitimate| 56623| 28
Actual Fraud| 20| 75

The optimized MLP detected 75 out of 95 fraudulent transactions while producing 28 false positives.

Compared with the initial threshold of 0.5, threshold optimization significantly improved Precision and F1-Score while maintaining a high Recall.

Conclusion: Threshold optimization improved the MLP's balance between detecting fraudulent transactions and reducing false alarms. The MLP achieved higher Recall than the final KNN model, although its F1-Score was slightly lower.
############## Mohammad H Hamedi ###############

# ############# 2 a ######################

# import numpy as np
# import pandas as pd

# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# import matplotlib.pyplot as plt

# quiz_data = pd.DataFrame({
#     "study_hours": [
#         4.8, 11.4, 8.9, 7.4, 2.3, 2.3, 1.2, 10.5, 7.4, 8.6,
#         0.7, 11.7, 10.1, 2.9, 2.6, 2.6, 4.0, 6.5, 5.5, 3.8,
#         7.5, 2.1, 3.9, 4.7, 5.7, 9.5, 2.8, 6.4, 7.3, 1.0,
#         7.5, 2.5, 1.2, 11.4, 11.6, 9.8, 4.0, 1.6, 8.4, 5.6,
#         1.9, 6.2, 0.9, 11.0, 3.5, 8.1, 4.1, 6.5, 6.8, 2.6,
#         11.7, 9.4, 11.3, 10.8, 7.4, 11.1, 1.5, 2.8, 1.0, 4.2
#     ],
#     "videos_watched": [
#         15, 12, 17, 14, 20, 23, 24, 12, 8, 14,
#         12, 0, 24, 6, 8, 23, 0, 11, 7, 23,
#         10, 18, 16, 7, 2, 2, 0, 4, 9, 6,
#         8, 6, 8, 7, 11, 1, 0, 15, 22, 22,
#         23, 4, 2, 11, 7, 21, 2, 0, 2, 4,
#         14, 13, 2, 0, 4, 22, 13, 6, 8, 14
#     ],
#     "practice_solved": [
#         14, 25, 12, 31, 38, 31, 3, 29, 36, 22,
#         38, 14, 28, 35, 12, 31, 6, 21, 27, 1,
#         5, 27, 27, 19, 29, 10, 27, 24, 38, 32,
#         0, 26, 12, 2, 38, 5, 7, 26, 8, 36,
#         32, 23, 14, 31, 31, 23, 11, 38, 1, 2,
#         36, 16, 1, 1, 27, 22, 36, 31, 32, 0
#     ],
#     "quiz_score": [
#         59.7, 94.2, 82.2, 83.1, 72.2, 62.8, 43.3, 97.3, 78.1, 88.6,
#         61.2, 86.6, 97.9, 59.2, 43.3, 72.4, 48.4, 74.1, 66.6, 54.6,
#         67.3, 55.2, 68.7, 54.5, 67.1, 69.7, 47.2, 62.9, 81.4, 50.7,
#         64.3, 53.8, 44.5, 88.3, 100.0, 67.1, 36.4, 59.6, 85.4, 80.9,
#         68.6, 69.8, 35.0, 100.0, 60.6, 82.2, 50.8, 77.4, 55.7, 32.3,
#         100.0, 77.8, 76.1, 74.3, 74.4, 100.0, 55.3, 56.6, 44.6, 47.0
#     ]
# })

# print(quiz_data.head())
# print("Dataset shape:", quiz_data.shape)

# X = quiz_data[
#     ["study_hours", "videos_watched", "practice_solved"]
# ]

# y = quiz_data["quiz_score"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )

# print("Training samples:", len(X_train))
# print("Testing samples:", len(X_test))

# ########## 2 b #########################

# # Train the Linear Regression model
# model = LinearRegression()
# model.fit(X_train, y_train)

# # Predict quiz scores
# y_pred = model.predict(X_test)

# print("Predicted scores:")
# print(y_pred)


# ######### 2 c ################

# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)

# print("Model Evaluation:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("R2 Score:", r2)

# ######### 2 d ###############

# plt.figure(figsize=(8, 6))

# plt.scatter(y_test, y_pred, color="blue", label="Predictions")

# min_value = min(y_test.min(), y_pred.min())
# max_value = max(y_test.max(), y_pred.max())

# plt.plot(
#     [min_value, max_value],
#     [min_value, max_value],
#     color="red",
#     linestyle="--",
#     label="Ideal Line (y=x)"
# )

# plt.xlabel("Actual Quiz Scores")
# plt.ylabel("Predicted Quiz Scores")
# plt.title("Predicted vs Actual Quiz Scores")

# plt.legend()
# plt.grid(True)
# plt.show()

# ################## 2 e ##################

# print("Model Coefficients:")

# for feature, coefficient in zip(X.columns, model.coef_):
#     print(feature, ":", coefficient)

# print("Intercept:", model.intercept_)


# # Question 3: Logistic Regression and Imbalanced Data

# import pandas as pd

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.linear_model import LogisticRegression

# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     confusion_matrix
# )


# # Part 1: Implement

# # 1-a: Create the dataset

# gym_data = pd.DataFrame({
#     "visits_per_month": [
#         6,5,0,4,15,12,18,4,17,6,6,0,11,18,8,0,16,12,16,14,
#         17,13,3,19,13,15,15,4,0,16,18,15,0,11,4,0,0,5,17,15,
#         17,10,0,6,5,10,14,4,13,19,6,7,17,4,5,17,3,7,0,12,
#         19,12,1,14,13,9,11,6,8,19,12,8,10,17,14,5,12,7,2,4,
#         14,12,9,16,11,9,3,10,4,16
#     ],

#     "avg_session_min": [
#         51.1,40.8,15.4,74.2,42.2,44.3,26.8,54.0,66.4,56.7,
#         25.1,18.6,66.3,73.9,48.1,13.9,40.4,27.1,49.5,51.0,
#         42.2,51.2,13.4,43.6,54.7,49.9,74.3,47.5,11.3,25.4,
#         51.7,47.2,12.6,32.4,54.5,11.0,13.1,28.6,33.4,45.6,
#         38.9,64.9,24.3,58.1,42.0,72.3,66.1,53.3,64.1,25.1,
#         68.6,52.4,49.4,63.6,63.1,62.6,17.9,71.0,13.2,50.1,
#         59.8,48.8,22.6,27.8,49.8,30.3,51.6,56.8,33.3,54.3,
#         31.1,52.9,35.4,65.0,37.1,47.1,73.8,59.7,12.0,59.5,
#         72.2,52.2,62.6,51.2,37.1,46.4,16.8,39.4,37.3,42.7
#     ],

#     "days_since_last_visit": [
#         8,10,21,1,10,11,8,1,14,3,7,41,1,6,14,20,8,7,12,14,
#         2,14,23,12,7,4,10,5,46,4,11,4,58,11,10,26,49,4,14,5,
#         13,5,43,13,10,7,1,5,2,13,14,11,1,12,3,7,27,3,25,9,
#         1,5,27,11,8,4,9,0,9,5,12,10,5,1,4,2,12,10,55,10,
#         8,14,13,8,3,11,34,12,6,8
#     ],

#     "has_personal_trainer": [
#         1,1,0,1,1,0,1,1,1,1,1,0,1,0,1,0,1,1,0,1,
#         1,1,1,1,1,1,0,1,0,1,0,0,0,0,0,1,0,1,0,1,
#         0,0,0,0,0,1,0,1,0,1,1,1,1,1,0,1,0,1,0,1,
#         1,1,1,1,1,1,0,1,0,1,1,1,1,1,1,1,0,1,0,1,
#         0,1,1,0,1,1,0,1,1,0
#     ],

#     "churned": [
#         0,0,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,
#         0,0,1,0,0,0,0,0,1,0,0,0,1,0,0,1,1,0,0,0,
#         0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,
#         0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
#         0,1,0,0,0,0,0,0,0,1
#     ]
# })

# print("First 5 Rows:")
# print(gym_data.head())

# print("\nDataset Shape:")
# print(gym_data.shape)


# # Calculate class counts and percentages

# print("\nChurn Counts:")
# print(gym_data["churned"].value_counts().sort_index())

# print("\nChurn Percentages:")
# print(
#     gym_data["churned"]
#     .value_counts(normalize=True)
#     .sort_index() * 100
# )


# # 1-b: Split the dataset

# X = gym_data.drop("churned", axis=1)
# y = gym_data["churned"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# print("\nTraining Samples:", len(X_train))
# print("Testing Samples:", len(X_test))


# # 1-c: Standardize and train the model

# scaler = StandardScaler()

# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# model = LogisticRegression()

# model.fit(X_train_scaled, y_train)

# print("\nModel Training Completed!")


# # 1-d: Evaluate the model

# y_pred = model.predict(X_test_scaled)

# accuracy = accuracy_score(y_test, y_pred)
# precision = precision_score(y_test, y_pred, zero_division=0)
# recall = recall_score(y_test, y_pred, zero_division=0)
# f1 = f1_score(y_test, y_pred, zero_division=0)

# cm = confusion_matrix(y_test, y_pred)

# print("\nModel Evaluation:")
# print("Accuracy:", accuracy)
# print("Precision:", precision)
# print("Recall:", recall)
# print("F1 Score:", f1)

# print("\nConfusion Matrix:")
# print(cm)


# # Part 2: Observe

# tn, fp, fn, tp = cm.ravel()

# print("\nConfusion Matrix Details:")
# print("True Negative (TN):", tn)
# print("False Positive (FP):", fp)
# print("False Negative (FN):", fn)
# print("True Positive (TP):", tp)


# # Part 3: Reason

# # 3-a: Check whether the dataset is balanced

# class_percentages = y.value_counts(normalize=True) * 100

# print("\nClass Distribution:")
# print(class_percentages)

# dummy_accuracy = (y == 0).mean()

# print(
#     "\nDummy Model Accuracy "
#     "(Always Predicting 0):",
#     dummy_accuracy
# )


# # 3-b: Explain Precision, Recall and errors

# print("\nPrecision measures how many predicted churn cases were correct.")
# print("Recall measures how many actual churn cases were detected.")

# print("False Negative: An at-risk customer is missed.")
# print("False Positive: A loyal customer is incorrectly flagged.")


# # 3-c: Coupon strategy

# print("\nCoupon Strategy:")
# print(
#     "False Positive is generally less costly "
#     "because the customer receives an unnecessary discount."
# )
# print(
#     "False Negative can be more costly because "
#     "a customer who may leave is not identified."
# )


# # 3-d: Change the classification threshold to 0.3

# y_prob = model.predict_proba(X_test_scaled)[:, 1]

# print("\nPredicted Probabilities:")
# print(y_prob)

# threshold = 0.3

# y_pred_03 = (y_prob >= threshold).astype(int)

# accuracy_03 = accuracy_score(y_test, y_pred_03)
# precision_03 = precision_score(y_test, y_pred_03, zero_division=0)
# recall_03 = recall_score(y_test, y_pred_03, zero_division=0)
# f1_03 = f1_score(y_test, y_pred_03, zero_division=0)

# cm_03 = confusion_matrix(y_test, y_pred_03)

# print("\nEvaluation with Threshold = 0.3:")
# print("Accuracy:", accuracy_03)
# print("Precision:", precision_03)
# print("Recall:", recall_03)
# print("F1 Score:", f1_03)

# print("\nConfusion Matrix with Threshold = 0.3:")
# print(cm_03)


# ########### Question 4: KNN Regression - Flight Ticket Price ###########

# import pandas as pd

# # Create the flight dataset
# flight_data = pd.DataFrame({
#     "days_before_flight": [
#         26, 64, 81, 82, 56, 14, 77, 34, 72, 83,
#         25, 49, 33, 46, 5, 35, 13, 2, 75, 38,
#         85, 82, 25, 18, 68, 71, 44, 65, 80, 24,
#         28, 71, 11, 58, 28, 45, 15, 8, 56, 80,
#         65, 41, 28, 6, 54, 72, 51, 60, 2, 4,
#         9, 88, 82, 69, 73
#     ],

#     "distance_km": [
#         575, 2245, 1234, 3510, 2458, 1752, 564, 1229, 685, 1291,
#         4245, 718, 319, 3456, 2142, 743, 793, 1140, 1362, 2259,
#         419, 4258, 4171, 3104, 3216, 3504, 2533, 2669, 2088, 4486,
#         930, 4032, 662, 3818, 4016, 3190, 4378, 1985, 1231, 2813,
#         2866, 4244, 2077, 614, 3949, 1424, 4340, 1105, 1929, 2600,
#         3550, 4009, 2305, 2051, 2358
#     ],

#     "num_stops": [
#         0, 1, 0, 1, 0, 0, 2, 2, 2, 0,
#         0, 2, 0, 1, 1, 1, 0, 1, 2, 2,
#         2, 2, 0, 1, 2, 2, 0, 0, 2, 1,
#         1, 2, 0, 1, 1, 2, 2, 1, 2, 2,
#         1, 1, 0, 2, 1, 2, 1, 0, 1, 0,
#         2, 0, 2, 2, 1
#     ],

#     "ticket_price_usd": [
#         335, 380, 275, 391, 458, 431, 61, 331, 133, 233,
#         683, 214, 308, 506, 476, 298, 402, 480, 162, 390,
#         63, 425, 705, 569, 368, 400, 474, 375, 233, 703,
#         354, 443, 380, 492, 571, 475, 663, 495, 207, 287,
#         401, 595, 453, 357, 544, 189, 552, 254, 476, 609,
#         611, 456, 224, 246, 315
#     ]
# })

# # Display the first five rows
# print("First 5 Rows:")
# print(flight_data.head())

# # Display dataset shape
# print("\nDataset Shape:")
# print(flight_data.shape)

# from sklearn.model_selection import train_test_split

# # Separate features and target
# X = flight_data.drop("ticket_price_usd", axis=1)
# y = flight_data["ticket_price_usd"]

# # Split data into training and testing sets
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )

# print("Training Features Shape:", X_train.shape)
# print("Testing Features Shape:", X_test.shape)

# print("Training Target Shape:", y_train.shape)
# print("Testing Target Shape:", y_test.shape)

# from sklearn.preprocessing import StandardScaler
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# # Create the scaler
# scaler = StandardScaler()

# # Standardize training and testing features
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # Create and train the KNN model
# knn_model = KNeighborsRegressor(n_neighbors=5)

# knn_model.fit(X_train_scaled, y_train)

# # Make predictions
# y_pred = knn_model.predict(X_test_scaled)

# # Evaluate the model
# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)

# print("Model Evaluation:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("R2 Score:", r2)

# ########## Compare Different K Values ##########

# k_values = [1, 3, 5, 7, 9, 15]

# r2_scores = {}

# for k in k_values:

#     model = KNeighborsRegressor(n_neighbors=k)

#     model.fit(X_train_scaled, y_train)

#     predictions = model.predict(X_test_scaled)

#     score = r2_score(y_test, predictions)

#     r2_scores[k] = score

#     print(f"K={k}, R2 Score={score:.4f}")

# ########## Predict Flight Ticket Price ##########

# # Find the best K value
# best_k = max(r2_scores, key=r2_scores.get)

# print("Best K:", best_k)

# # Create the best KNN model
# best_model = KNeighborsRegressor(n_neighbors=best_k)

# # Train the model
# best_model.fit(X_train_scaled, y_train)

# # Create new flight data
# new_flight = pd.DataFrame({
#     "days_before_flight": [20],
#     "distance_km": [2000],
#     "num_stops": [1]
# })

# # Standardize new flight data
# new_flight_scaled = scaler.transform(new_flight)

# # Predict ticket price
# predicted_price = best_model.predict(new_flight_scaled)

# print("Predicted Ticket Price:", predicted_price[0])


# ########## Question 5: Decision Tree - Cheat Detection ##########

# from sklearn.datasets import make_classification
# import pandas as pd

# # Generate a synthetic dataset
# X, y = make_classification(
#     n_samples=400,
#     n_features=4,
#     n_informative=3,
#     n_redundant=0,
#     n_clusters_per_class=2,
#     weights=[0.82, 0.18],
#     flip_y=0.05,
#     class_sep=0.9,
#     random_state=42
# )

# # Define feature names
# feature_names = [
#     "accuracy_pct",
#     "reaction_time_ms",
#     "headshot_rate_pct",
#     "reports_count"
# ]

# # Create a DataFrame
# cheat_data = pd.DataFrame(X, columns=feature_names)

# # Add the target column
# cheat_data["is_cheater"] = y

# # Display the first five rows
# print("First 5 Rows:")
# print(cheat_data.head())

# # Display dataset shape
# print("\nDataset Shape:")
# print(cheat_data.shape)

# # Display class distribution
# print("\nClass Distribution:")
# print(cheat_data["is_cheater"].value_counts())

# ########## Split Dataset ##########

# from sklearn.model_selection import train_test_split

# # Separate features and target
# X = cheat_data[feature_names]
# y = cheat_data["is_cheater"]

# # Split the dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.30,
#     random_state=42,
#     stratify=y
# )

# # Display dataset shapes
# print("Training Features Shape:", X_train.shape)
# print("Testing Features Shape:", X_test.shape)

# print("Training Target Shape:", y_train.shape)
# print("Testing Target Shape:", y_test.shape)

# # Display class distribution in training and testing sets
# print("\nTraining Class Distribution:")
# print(y_train.value_counts())

# print("\nTesting Class Distribution:")
# print(y_test.value_counts())

# ########## Train Three Decision Tree Models ##########

# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score

# # Create three Decision Tree models
# model_1 = DecisionTreeClassifier(
#     max_depth=1,
#     random_state=42
# )

# model_2 = DecisionTreeClassifier(
#     max_depth=4,
#     random_state=42
# )

# model_3 = DecisionTreeClassifier(
#     random_state=42
# )

# # Train the models
# model_1.fit(X_train, y_train)
# model_2.fit(X_train, y_train)
# model_3.fit(X_train, y_train)

# # Store models
# models = {
#     "max_depth=1": model_1,
#     "max_depth=4": model_2,
#     "Unlimited Depth": model_3
# }

# # Evaluate training and testing accuracy
# for model_name, model in models.items():

#     train_predictions = model.predict(X_train)
#     test_predictions = model.predict(X_test)

#     train_accuracy = accuracy_score(
#         y_train,
#         train_predictions
#     )

#     test_accuracy = accuracy_score(
#         y_test,
#         test_predictions
#     )

#     print("\nModel:", model_name)
#     print("Train Accuracy:", train_accuracy)
#     print("Test Accuracy:", test_accuracy)
#     print("Train - Test:", train_accuracy - test_accuracy)



# ########## Question 6: K-Means - Music Listener Clustering ##########

# import pandas as pd

# # Create the listener dataset
# listener_data = pd.DataFrame({
#     "weekly_listening_hours": [
#         9.4, 3.0, 4.6, 29.3, 27.2, 9.6, 31.9, 16.8,
#         8.2, 12.3, 4.7, 8.8, 32.3, 8.2, 21.8, 1.4,
#         5.8, 25.3, 22.7, 22.2, 15.7, 2.2, 31.5, 25.1,
#         2.5, 12.3, 32.4, 4.7, 4.0, 25.9, 4.8, 3.3,
#         2.2, 4.4, 11.1, 12.7, 17.6, 11.5, 24.2, 17.1,
#         23.9, 14.7, 5.0, 3.1, 17.7, 20.3, 30.2, 5.5
#     ],

#     "followed_genres_count": [
#         5, 1, 3, 11, 14, 7, 11, 7,
#         4, 8, 1, 4, 12, 7, 12, 3,
#         1, 14, 11, 10, 6, 2, 12, 12,
#         1, 6, 14, 1, 3, 8, 3, 3,
#         1, 2, 6, 5, 4, 5, 12, 5,
#         14, 5, 2, 3, 7, 8, 12, 3
#     ]
# })

# # Display the first five rows
# print("First 5 Rows:")
# print(listener_data.head())

# # Display the total number of samples
# print("\nTotal Number of Samples:")
# print(listener_data.shape[0])

# # Display dataset shape
# print("\nDataset Shape:")
# print(listener_data.shape)

# ########## Standardize Features ##########

# from sklearn.preprocessing import StandardScaler

# # Create the scaler
# scaler = StandardScaler()

# # Standardize the listener data
# scaled_data = scaler.fit_transform(listener_data)

# # Display standardized data
# print("Standardized Data (First 5 Rows):")
# print(scaled_data[:5])

# # Display standardized data shape
# print("\nStandardized Data Shape:")
# print(scaled_data.shape)

# ########## Train K-Means Model ##########

# from sklearn.cluster import KMeans

# # Create the K-Means model with 3 clusters
# kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# # Train the model and predict cluster labels
# cluster_labels = kmeans.fit_predict(scaled_data)

# # Add cluster labels to the original dataset
# listener_data["cluster"] = cluster_labels

# # Display the first 10 rows with cluster labels
# print("Data with Cluster Labels:")
# print(listener_data.head(10))

# # Display the number of members in each cluster
# print("\nNumber of Members in Each Cluster:")
# print(listener_data["cluster"].value_counts().sort_index())

# ########## Visualize Clusters and Centroids ##########

# import matplotlib.pyplot as plt

# # Convert centroids back to original feature scale
# centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)

# # Create scatter plot
# plt.figure(figsize=(10, 6))

# plt.scatter(
#     listener_data["weekly_listening_hours"],
#     listener_data["followed_genres_count"],
#     c=cluster_labels,
#     cmap="viridis",
#     s=70,
#     label="Users"
# )

# # Display cluster centroids
# plt.scatter(
#     centroids_original[:, 0],
#     centroids_original[:, 1],
#     c="red",
#     marker="X",
#     s=250,
#     label="Centroids"
# )

# plt.xlabel("Weekly Listening Hours")
# plt.ylabel("Followed Genres Count")
# plt.title("K-Means Clustering of Music Listeners")
# plt.legend()
# plt.grid(True)

# plt.show()

# # Print centroids in standardized scale
# print("Centroids in Standardized Scale:")
# print(kmeans.cluster_centers_)

# # Print centroids in original scale
# print("\nCentroids in Original Scale:")
# print(centroids_original)

# ########## Observe Cluster Statistics ##########

# # Calculate mean values and member counts for each cluster
# cluster_summary = listener_data.groupby("cluster").agg(
#     mean_listening_hours=("weekly_listening_hours", "mean"),
#     mean_genres_count=("followed_genres_count", "mean"),
#     member_count=("cluster", "count")
# )

# # Display cluster summary
# print("Cluster Summary:")
# print(cluster_summary.round(2))

# ########## K-Means with 2 Clusters ##########

# # Create and train the model
# kmeans_2 = KMeans(n_clusters=2, random_state=42, n_init=10)

# # Predict cluster labels
# labels_2 = kmeans_2.fit_predict(scaled_data)

# # Convert centroids to original scale
# centroids_2 = scaler.inverse_transform(kmeans_2.cluster_centers_)

# # Display member counts
# print("Number of Members in Each Cluster (K=2):")
# print(pd.Series(labels_2).value_counts().sort_index())

# # Plot the clusters
# plt.figure(figsize=(10, 6))

# plt.scatter(
#     listener_data["weekly_listening_hours"],
#     listener_data["followed_genres_count"],
#     c=labels_2,
#     cmap="viridis",
#     s=70
# )

# plt.scatter(
#     centroids_2[:, 0],
#     centroids_2[:, 1],
#     c="red",
#     marker="X",
#     s=250,
#     label="Centroids"
# )

# plt.xlabel("Weekly Listening Hours")
# plt.ylabel("Followed Genres Count")
# plt.title("K-Means Clustering (K=2)")
# plt.legend()
# plt.grid(True)
# plt.show()

# ########## K-Means with 6 Clusters ##########

# # Create and train the model
# kmeans_6 = KMeans(n_clusters=6, random_state=42, n_init=10)

# # Predict cluster labels
# labels_6 = kmeans_6.fit_predict(scaled_data)

# # Convert centroids to original scale
# centroids_6 = scaler.inverse_transform(kmeans_6.cluster_centers_)

# # Display member counts
# print("Number of Members in Each Cluster (K=6):")
# print(pd.Series(labels_6).value_counts().sort_index())

# # Plot the clusters
# plt.figure(figsize=(10, 6))

# plt.scatter(
#     listener_data["weekly_listening_hours"],
#     listener_data["followed_genres_count"],
#     c=labels_6,
#     cmap="viridis",
#     s=70
# )

# plt.scatter(
#     centroids_6[:, 0],
#     centroids_6[:, 1],
#     c="red",
#     marker="X",
#     s=250,
#     label="Centroids"
# )

# plt.xlabel("Weekly Listening Hours")
# plt.ylabel("Followed Genres Count")
# plt.title("K-Means Clustering (K=6)")
# plt.legend()
# plt.grid(True)
# plt.show()


########## Challenge - Part A: Data Splitting ##########

from sklearn.model_selection import train_test_split

# Separate features and target
X = smart_home_data.drop("outage_risk", axis=1)
y = smart_home_data["outage_risk"]

# Split the dataset while preserving class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset information
print("Dataset Shape:", smart_home_data.shape)
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Display class distribution
print("\nOriginal Class Distribution:")
print(y.value_counts().sort_index())

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Class Distribution:")
print(y_test.value_counts().sort_index())

# Display class percentages
print("\nTraining Class Percentages:")
print((y_train.value_counts(normalize=True) * 100).sort_index())

print("\nTesting Class Percentages:")
print((y_test.value_counts(normalize=True) * 100).sort_index())
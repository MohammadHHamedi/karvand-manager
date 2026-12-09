
# Import required libraries
import joblib
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    make_scorer
)

from data_prep import load_data, clean_data, prepare_data, scale_data


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# Define evaluation metrics
scoring = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0)
}


# Define a function to evaluate model predictions
def evaluate_model(name, y_true, y_pred):
    print(f"\n{name} Performance")
    print("-" * 50)

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1-Score:", f1_score(y_true, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))


# Phase 1: Load and inspect the dataset
df = load_data()


# Phase 2: Clean the dataset
df = clean_data(df)


# Phase 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = prepare_data(df)


# Phase 4: Scale features without data leakage
X_train_scaled, X_test_scaled, scaler = scale_data(X_train, X_test)


# Phase 5: Define cross-validation strategy
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Phase 6: Train and evaluate Logistic Regression
print("\n" + "=" * 60)
print("LOGISTIC REGRESSION")
print("=" * 60)

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train_scaled, y_train)

logistic_predictions = logistic_model.predict(X_test_scaled)

evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_predictions
)


# Phase 7: Tune KNN hyperparameters using training data only
print("\n" + "=" * 60)
print("KNN HYPERPARAMETER ANALYSIS")
print("=" * 60)

knn_results = {}

for k in [1, 5, 20]:

    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=k,
            n_jobs=-1
        ))
    ])

    cv_result = cross_validate(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    knn_results[k] = {
        "precision": cv_result["test_precision"].mean(),
        "recall": cv_result["test_recall"].mean(),
        "f1": cv_result["test_f1"].mean()
    }

    print(f"\nK = {k}")
    print("Mean Precision:", knn_results[k]["precision"])
    print("Mean Recall:", knn_results[k]["recall"])
    print("Mean F1-Score:", knn_results[k]["f1"])


# Select the best K using mean cross-validation F1-score
best_k = max(
    knn_results,
    key=lambda k: (
        knn_results[k]["f1"],
        knn_results[k]["precision"]
    )
)

print("\nSelected K:", best_k)


# Phase 8: Train and evaluate the selected KNN model
print("\n" + "=" * 60)
print("SELECTED KNN MODEL")
print("=" * 60)

knn_model = KNeighborsClassifier(
    n_neighbors=best_k,
    n_jobs=-1
)

knn_model.fit(X_train_scaled, y_train)

# Phase 9: Perform threshold analysis using Logistic Regression out-of-fold predictions
print("\n" + "=" * 60)
print("LOGISTIC REGRESSION THRESHOLD ANALYSIS")
print("=" * 60)

threshold_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

oof_probabilities = cross_val_predict(
    threshold_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

threshold_results = {}

for threshold in [0.3, 0.5, 0.7]:

    threshold_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_train,
        threshold_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_train,
        threshold_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_train,
        threshold_predictions,
        zero_division=0
    )

    threshold_results[threshold] = {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    print(f"\nThreshold = {threshold}")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1)


# Select the threshold with the best F1-score
best_logistic_threshold = max(
    threshold_results,
    key=lambda threshold: (
        threshold_results[threshold]["f1"],
        threshold_results[threshold]["precision"]
    )
)

print("\nBest Logistic Regression Threshold:", best_logistic_threshold)


# Use the default majority-vote threshold for the final KNN model
final_threshold = 0.5

print("Final KNN Threshold:", final_threshold)

# Phase 10: Evaluate the selected KNN model on the test set
knn_probabilities = knn_model.predict_proba(X_test_scaled)[:, 1]

# Apply the final KNN classification threshold
knn_predictions = (
    knn_probabilities >= final_threshold
).astype(int)

evaluate_model(
    "Selected KNN",
    y_test,
    knn_predictions
)


# Phase 11: Train and evaluate Decision Tree
print("\n" + "=" * 60)
print("DECISION TREE")
print("=" * 60)

tree_model = DecisionTreeClassifier(
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

evaluate_model(
    "Decision Tree",
    y_test,
    tree_predictions
)


# Phase 12: Perform five-fold cross-validation
print("\n" + "=" * 60)
print("FIVE-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 60)

logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

logistic_cv = cross_validate(
    logistic_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

tree_cv = cross_validate(
    DecisionTreeClassifier(random_state=42),
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=True,
    n_jobs=1
)

cv_summary = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Precision": logistic_cv["test_precision"].mean(),
        "Recall": logistic_cv["test_recall"].mean(),
        "F1-Score": logistic_cv["test_f1"].mean()
    },
    {
        "Model": f"KNN (k={best_k})",
        "Precision": knn_results[best_k]["precision"],
        "Recall": knn_results[best_k]["recall"],
        "F1-Score": knn_results[best_k]["f1"]
    },
    {
        "Model": "Decision Tree",
        "Precision": tree_cv["test_precision"].mean(),
        "Recall": tree_cv["test_recall"].mean(),
        "F1-Score": tree_cv["test_f1"].mean()
    }
])

print("\nCross-Validation Results:")
print(cv_summary.to_string(index=False))


# Phase 13: Analyze Decision Tree overfitting
print("\n" + "=" * 60)
print("DECISION TREE OVERFITTING ANALYSIS")
print("=" * 60)

tree_train_f1 = tree_cv["train_f1"].mean()
tree_validation_f1 = tree_cv["test_f1"].mean()

print("Mean Training F1-Score:", tree_train_f1)
print("Mean Validation F1-Score:", tree_validation_f1)
print("F1-Score Difference:", tree_train_f1 - tree_validation_f1)

if tree_train_f1 - tree_validation_f1 > 0.05:
    print("The Decision Tree shows signs of overfitting.")
else:
    print("No major overfitting gap was observed.")


# Phase 14: Compare scaled and unscaled KNN
print("\n" + "=" * 60)
print("EFFECT OF FEATURE SCALING")
print("=" * 60)

unscaled_knn = KNeighborsClassifier(
    n_neighbors=best_k,
    n_jobs=-1
)

unscaled_knn.fit(X_train, y_train)

unscaled_predictions = unscaled_knn.predict(X_test)

scaled_predictions = knn_model.predict(X_test_scaled)

print("\nUnscaled KNN:")
print("Precision:", precision_score(y_test, unscaled_predictions, zero_division=0))
print("Recall:", recall_score(y_test, unscaled_predictions, zero_division=0))
print("F1-Score:", f1_score(y_test, unscaled_predictions, zero_division=0))

print("\nScaled KNN:")
print("Precision:", precision_score(y_test, scaled_predictions, zero_division=0))
print("Recall:", recall_score(y_test, scaled_predictions, zero_division=0))
print("F1-Score:", f1_score(y_test, scaled_predictions, zero_division=0))


# Phase 15: Save the final model, scaler, and threshold
print("\n" + "=" * 60)
print("SAVING FINAL MODEL")
print("=" * 60)

joblib.dump(knn_model, MODELS_DIR / "model.pkl")
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
# Save the final KNN threshold
joblib.dump(final_threshold, MODELS_DIR / "threshold.pkl")

print("Model saved successfully.")
print("Scaler saved successfully.")
print("Threshold saved successfully.")
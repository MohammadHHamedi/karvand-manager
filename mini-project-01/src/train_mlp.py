# Import required libraries
import numpy as np
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_prep import load_data, clean_data, prepare_data


# Set random seeds for reproducibility
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# Set project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "mlp_model.pth"
SCALER_PATH = MODELS_DIR / "mlp_scaler.pkl"


# Set training configuration
BATCH_SIZE = 2048
EPOCHS = 20
LEARNING_RATE = 0.001


# Define the neural network architecture
class FraudDetectionMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Define a reusable training function
def train_model(X, y, input_size):

    torch.manual_seed(RANDOM_STATE)

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        np.asarray(y).reshape(-1, 1),
        dtype=torch.float32
    )

    dataset = TensorDataset(X_tensor, y_tensor)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    negative_count = np.sum(np.asarray(y) == 0)
    positive_count = np.sum(np.asarray(y) == 1)

    positive_weight = negative_count / positive_count

    model = FraudDetectionMLP(input_size)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight])
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"- Loss: {average_loss:.4f}"
            )

    return model


# Generate fraud probabilities
def get_probabilities(model, X):

    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits).numpy().flatten()

    return probabilities


# Load and prepare the dataset
print("\nLoading dataset...")

df = load_data()
df = clean_data(df)

X_train, X_test, y_train, y_test = prepare_data(df)


# Split training data into training and validation sets
X_fit, X_validation, y_fit, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    stratify=y_train,
    random_state=RANDOM_STATE
)

print("\nValidation Split")
print("----------------")
print(f"Training Samples: {len(X_fit)}")
print(f"Validation Samples: {len(X_validation)}")


# Fit the validation scaler only on training data
validation_scaler = StandardScaler()

X_fit_scaled = validation_scaler.fit_transform(X_fit)
X_validation_scaled = validation_scaler.transform(X_validation)


# Train the validation model
print("\nTraining Validation Model...")
validation_model = train_model(
    X_fit_scaled,
    y_fit,
    X_fit_scaled.shape[1]
)


# Generate validation probabilities
validation_probabilities = get_probabilities(
    validation_model,
    X_validation_scaled
)

y_validation_array = np.asarray(y_validation).astype(int)


# Evaluate different classification thresholds
print("\nThreshold Tuning Results")
print("------------------------")

thresholds = np.arange(0.05, 1.00, 0.05)

threshold_results = []

for threshold in thresholds:

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation_array,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation_array,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation_array,
        predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# Select the threshold with the highest F1-Score
best_result = max(
    threshold_results,
    key=lambda result: (
        result["f1"],
        result["precision"]
    )
)

best_threshold = best_result["threshold"]

print("\nSelected Threshold")
print("------------------")
print(f"Best Threshold: {best_threshold:.2f}")
print(f"Validation Precision: {best_result['precision']:.6f}")
print(f"Validation Recall: {best_result['recall']:.6f}")
print(f"Validation F1-Score: {best_result['f1']:.6f}")


# Retrain the final model using the complete training dataset
print("\nRetraining Final Neural Network...")

final_scaler = StandardScaler()

X_train_scaled = final_scaler.fit_transform(X_train)
X_test_scaled = final_scaler.transform(X_test)

final_model = train_model(
    X_train_scaled,
    y_train,
    X_train_scaled.shape[1]
)


# Evaluate the final model on the test dataset
test_probabilities = get_probabilities(
    final_model,
    X_test_scaled
)

y_test_array = np.asarray(y_test).astype(int)

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# Calculate final evaluation metrics
accuracy = accuracy_score(
    y_test_array,
    test_predictions
)

precision = precision_score(
    y_test_array,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test_array,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test_array,
    test_predictions,
    zero_division=0
)

conf_matrix = confusion_matrix(
    y_test_array,
    test_predictions
)


# Display final evaluation results
print("\nFinal Neural Network Evaluation")
print("--------------------------------")

print(f"Selected Threshold: {best_threshold:.2f}")
print(f"Accuracy:  {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall:    {recall:.6f}")
print(f"F1-Score:  {f1:.6f}")

print("\nConfusion Matrix:")
print(conf_matrix)


# Save the final model and scaler
torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "input_size": X_train_scaled.shape[1],
        "threshold": best_threshold
    },
    MODEL_PATH
)

joblib.dump(
    final_scaler,
    SCALER_PATH
)

print("\nFinal Neural Network Model Saved Successfully!")
print(f"Model Path: {MODEL_PATH}")
print(f"Scaler Path: {SCALER_PATH}")
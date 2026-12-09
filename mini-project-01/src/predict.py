
# Import required libraries
import joblib
import json
import pandas as pd

from pathlib import Path


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.pkl"


# Define the expected input features
FEATURE_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8", "V9", "V10", "V11", "V12", "V13", "V14",
    "V15", "V16", "V17", "V18", "V19", "V20", "V21",
    "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]


# Load the trained model, scaler, and threshold
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
threshold = joblib.load(THRESHOLD_PATH)


# Define the prediction function
def predict_transaction(transaction):

    # Check for missing input features
    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Check for unexpected input features
    extra_features = [
        feature for feature in transaction
        if feature not in FEATURE_COLUMNS
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Convert the input transaction into a DataFrame
    input_data = pd.DataFrame(
        [transaction],
        columns=FEATURE_COLUMNS
    )

    # Apply the saved scaler
    scaled_data = scaler.transform(input_data)

    # Calculate the fraud probability
    probability = model.predict_proba(scaled_data)[0][1]

    # Apply the saved classification threshold
    prediction = int(probability >= threshold)

    # Prepare the prediction result
    result = {
        "prediction": "Fraud" if prediction == 1 else "Legitimate",
        "class_id": prediction,
        "probability": float(probability),
        "threshold": float(threshold),
        "status": "Success"
    }

    return result


# Receive JSON input and return JSON output
if __name__ == "__main__":

    # Read transaction data from standard input
    transaction_json = input("Enter transaction JSON: ")

    try:
        # Convert JSON text into a Python dictionary
        transaction = json.loads(transaction_json)

        # Run the prediction function
        result = predict_transaction(transaction)

        # Display the result as JSON
        print(json.dumps(result, indent=4))

    except (ValueError, json.JSONDecodeError) as error:
        print(json.dumps({
            "status": "Error",
            "message": str(error)
        }, indent=4))
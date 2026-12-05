# ==========================================
# Phase 10: Building the Prediction Script
# Section 36: Prediction Script
# ==========================================

# Project: Credit Card Fraud Detection
# Purpose: Predict fraudulent credit card transactions
# Model: Optimized K-Nearest Neighbors (KNN)
# Number of Neighbors: 3
# Classification Threshold: 0.34

import argparse
import json
import sys

import joblib
import pandas as pd

from pathlib import Path


# ==========================================
# Project Configuration
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODELS_DIR / "model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

THRESHOLD = 0.34

FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


# ==========================================
# Load Model and Scaler
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler file not found: {SCALER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# ==========================================
# Validate Input Features
# ==========================================

def prepare_features(data):

    missing_columns = [
        column for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    features = data[FEATURE_COLUMNS].copy()

    features = features.apply(
        pd.to_numeric,
        errors="raise"
    )

    return features


# ==========================================
# Generate Predictions
# ==========================================

def generate_predictions(data, model, scaler):

    features = prepare_features(data)

    scaled_features = scaler.transform(features)

    probabilities = model.predict_proba(
        scaled_features
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    results = []

    for probability, prediction in zip(
        probabilities, predictions
    ):

        results.append({
            "prediction": (
                "Fraud" if prediction == 1
                else "Legitimate"
            ),
            "class_id": int(prediction),
            "probability": float(probability),
            "threshold": THRESHOLD,
            "status": "success"
        })

    return results


# ==========================================
# Process JSON Input
# ==========================================

def predict_json(input_path, output_path, model, scaler):

    with open(input_path, "r", encoding="utf-8") as file:
        input_data = json.load(file)

    if isinstance(input_data, dict):
        if "transactions" in input_data:
            transactions = input_data["transactions"]
        else:
            transactions = [input_data]

    elif isinstance(input_data, list):
        transactions = input_data

    else:
        raise ValueError(
            "JSON input must be an object or a list of objects."
        )

    data = pd.DataFrame(transactions)

    predictions = generate_predictions(
        data, model, scaler
    )

    output_data = (
        predictions[0]
        if len(predictions) == 1
        and not isinstance(input_data, list)
        and "transactions" not in input_data
        else predictions
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            indent=4
        )

    print("JSON Predictions Completed Successfully!")
    print("Total Transactions:", len(predictions))
    print("Legitimate Transactions:", sum(
        item["class_id"] == 0 for item in predictions
    ))
    print("Fraudulent Transactions:", sum(
        item["class_id"] == 1 for item in predictions
    ))
    print("Classification Threshold:", THRESHOLD)
    print("Results Saved To:", output_path)


# ==========================================
# Process CSV Input
# ==========================================

def predict_csv(input_path, output_path, model, scaler):

    data = pd.read_csv(input_path)

    if "Class" in data.columns:
        data = data.drop(columns=["Class"])

    predictions = generate_predictions(
        data, model, scaler
    )

    results = data.copy()

    results["Fraud_Probability"] = [
        item["probability"] for item in predictions
    ]

    results["Predicted_Class"] = [
        item["class_id"] for item in predictions
    ]

    results["Prediction_Label"] = [
        item["prediction"] for item in predictions
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("CSV Predictions Completed Successfully!")
    print("Total Transactions:", len(results))
    print("Legitimate Transactions:",
          (results["Predicted_Class"] == 0).sum())
    print("Fraudulent Transactions:",
          (results["Predicted_Class"] == 1).sum())
    print("Classification Threshold:", THRESHOLD)
    print("Results Saved To:", output_path)


# ==========================================
# Main Function
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection"
    )

    parser.add_argument(
        "input",
        help="Path to the input JSON or CSV file"
    )

    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to the output JSON or CSV file"
    )

    args = parser.parse_args()

    try:

        input_path = Path(args.input)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Input file not found: {input_path}"
            )

        model, scaler = load_model()

        if args.output:
            output_path = Path(args.output)
        elif input_path.suffix.lower() == ".json":
            output_path = PROJECT_DIR / "prediction_output.json"
        elif input_path.suffix.lower() == ".csv":
            output_path = PROJECT_DIR / "prediction_results.csv"
        else:
            raise ValueError(
                "Unsupported input format. Use JSON or CSV."
            )

        file_extension = input_path.suffix.lower()

        if file_extension == ".json":

            predict_json(
                input_path,
                output_path,
                model,
                scaler
            )

        elif file_extension == ".csv":

            predict_csv(
                input_path,
                output_path,
                model,
                scaler
            )

        else:
            raise ValueError(
                "Unsupported input format. Use JSON or CSV."
            )

    except Exception as error:

        print("Error:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
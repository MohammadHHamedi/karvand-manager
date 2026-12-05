from pathlib import Path

import joblib
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"

RANDOM_STATE = 42
N_NEIGHBORS = 3


def load_training_data():
    X_train = pd.read_csv(
        PROCESSED_DIR / "X_train.csv"
    )

    y_train = pd.read_csv(
        PROCESSED_DIR / "y_train.csv"
    ).squeeze("columns")

    return X_train, y_train


def train_model(X_train, y_train):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    model = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    return model, scaler


def save_artifacts(model, scaler):
    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODELS_DIR / "model.pkl"
    )

    joblib.dump(
        scaler,
        MODELS_DIR / "scaler.pkl"
    )


def main():
    X_train, y_train = load_training_data()

    model, scaler = train_model(
        X_train,
        y_train
    )

    save_artifacts(model, scaler)

    print("Model Training Completed Successfully!")
    print("Model:", type(model).__name__)
    print("Number of Neighbors:", model.n_neighbors)
    print("Training Samples:", len(X_train))
    print("Number of Features:", X_train.shape[1])
    print("Model and Scaler Saved Successfully!")


if __name__ == "__main__":
    main()
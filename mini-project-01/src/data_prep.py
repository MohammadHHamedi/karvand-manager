from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    return data


def clean_data(data):
    data = data.drop_duplicates().copy()

    if data.isnull().sum().sum() > 0:
        raise ValueError(
            "Dataset contains missing values."
        )

    return data


def split_data(data):
    X = data.drop(columns=["Class"])
    y = data["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test
):
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train.to_csv(
        PROCESSED_DIR / "X_train.csv",
        index=False
    )

    X_test.to_csv(
        PROCESSED_DIR / "X_test.csv",
        index=False
    )

    y_train.to_csv(
        PROCESSED_DIR / "y_train.csv",
        index=False
    )

    y_test.to_csv(
        PROCESSED_DIR / "y_test.csv",
        index=False
    )


def main():
    data = load_data()

    data = clean_data(data)

    X_train, X_test, y_train, y_test = split_data(data)

    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("Data Preparation Completed Successfully!")
    print("Training Features:", X_train.shape)
    print("Testing Features:", X_test.shape)
    print("Training Samples:", len(y_train))
    print("Testing Samples:", len(y_test))


if __name__ == "__main__":
    main()
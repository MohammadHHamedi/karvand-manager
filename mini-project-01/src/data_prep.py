
# Import required libraries
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


# Load the dataset
def load_data():
    # Read the original dataset
    df = pd.read_csv(DATA_PATH)

    # Display dataset information
    print("\n" + "=" * 60)
    print("PHASE 1: DATA ANALYSIS")
    print("=" * 60)

    # Display dataset shape
    print("\n1. Dataset Shape")
    print("-" * 40)
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # Display dataset structure
    print("\n2. Dataset Structure")
    print("-" * 40)
    df.info()

    # Display descriptive statistics
    print("\n3. Descriptive Statistics")
    print("-" * 40)
    print(df.describe().T)

    # Check missing values
    print("\n4. Missing Values Analysis")
    print("-" * 40)
    missing_values = df.isnull().sum()
    print(missing_values)
    print("\nTotal Missing Values:", missing_values.sum())

    # Analyze class distribution
    print("\n5. Class Distribution Analysis")
    print("-" * 40)
    class_counts = df["Class"].value_counts().sort_index()
    class_percentages = df["Class"].value_counts(
        normalize=True
    ).sort_index() * 100

    print("Class Counts:")
    print(class_counts)

    print("\nClass Percentages:")
    print(class_percentages)

    print(
        "\nFraud Percentage:",
        round(class_percentages.get(1, 0), 6),
        "%"
    )

    # Return the original dataset
    return df


# Remove duplicate records
def clean_data(df):
    # Count duplicate records
    duplicate_count = df.duplicated().sum()

    # Calculate duplicate percentage
    duplicate_percentage = (
        duplicate_count / len(df)
    ) * 100

    # Display duplicate analysis
    print("\n" + "=" * 60)
    print("PHASE 2: DATA PREPROCESSING")
    print("=" * 60)

    print("\n1. Duplicate Analysis")
    print("-" * 40)
    print("Duplicate Records:", duplicate_count)
    print(
        "Duplicate Percentage:",
        round(duplicate_percentage, 4),
        "%"
    )

    # Remove duplicate records
    df_clean = df.drop_duplicates().copy()

    # Display cleaned dataset information
    print("\nDataset After Removing Duplicates:")
    print("Shape:", df_clean.shape)

    # Display class distribution after cleaning
    print("\nClass Distribution After Cleaning:")
    print(df_clean["Class"].value_counts().sort_index())

    return df_clean


# Separate features and target, then split the dataset
def prepare_data(df):
    # Separate input features and target variable
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Display feature and target information
    print("\n2. Features and Target Separation")
    print("-" * 40)
    print("Features Shape:", X.shape)
    print("Target Shape:", y.shape)

    # Split the dataset using stratified sampling
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Display training and testing information
    print("\n3. Stratified Train-Test Split")
    print("-" * 40)
    print("Training Features Shape:", X_train.shape)
    print("Testing Features Shape:", X_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts().sort_index())

    # Display fraud percentages in both sets
    print(
        "\nTraining Fraud Percentage:",
        round(y_train.mean() * 100, 4),
        "%"
    )

    print(
        "Testing Fraud Percentage:",
        round(y_test.mean() * 100, 4),
        "%"
    )

    return X_train, X_test, y_train, y_test

# Scale features without data leakage
def scale_data(X_train, X_test):
    # Create a StandardScaler instance
    scaler = StandardScaler()

    # Fit the scaler only on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform test data using the fitted scaler
    X_test_scaled = scaler.transform(X_test)

    # Display scaling information
    print("\n4. Feature Scaling")
    print("-" * 40)
    print("Training Scaled Shape:", X_train_scaled.shape)
    print("Testing Scaled Shape:", X_test_scaled.shape)

    print("Training Scaled Mean:", X_train_scaled.mean())
    print("Training Scaled Standard Deviation:", X_train_scaled.std())
    print("Testing Scaled Mean:", X_test_scaled.mean())

    # Explain data leakage prevention
    print("\n5. Preventing Data Leakage")
    print("-" * 40)
    print("Scaler was fitted only on training data.")
    print("Testing data was transformed using the fitted scaler.")
    print("Data leakage was prevented successfully.")

    return X_train_scaled, X_test_scaled, scaler


# Save processed training and testing datasets
def save_processed_data(X_train, X_test, y_train, y_test):
    # Create the processed data directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save training and testing features
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

    # Save training and testing targets
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    # Display saving information
    print("\n6. Saving Processed Data")
    print("-" * 40)
    print("Processed datasets saved successfully!")
    print("Directory:", PROCESSED_DIR)


# Run the complete data preparation pipeline
if __name__ == "__main__":
    # Load and analyze the original dataset
    df = load_data()

    # Clean the dataset
    df_clean = clean_data(df)

    # Prepare training and testing data
    X_train, X_test, y_train, y_test = prepare_data(df_clean)

    # Save the unscaled training and testing datasets
    save_processed_data(X_train, X_test, y_train, y_test)

    # Scale the training and testing features
    X_train_scaled, X_test_scaled, scaler = scale_data(
        X_train,
        X_test
    )

    # Display final pipeline results
    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("Clean Dataset Shape:", df_clean.shape)
    print("Training Features Shape:", X_train_scaled.shape)
    print("Testing Features Shape:", X_test_scaled.shape)
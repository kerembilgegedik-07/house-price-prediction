"""Download and prepare the Ames Housing dataset."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "SalePrice"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset() -> pd.DataFrame:
    """Download the dataset from OpenML."""

    print("Loading Ames Housing dataset...")

    dataset = fetch_openml(
        data_id=42165,
        target_column=TARGET,
        as_frame=True
    )

    df = dataset.frame.copy()

    df[TARGET] = pd.to_numeric(df[TARGET])

    if df[TARGET].isna().any():
        raise ValueError("Missing values in target column.")

    print("Dataset loaded successfully.")

    return df


def save_dataset(df: pd.DataFrame) -> None:
    """Save raw data and create train-test splits."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        RAW_DATA_DIR / "ames_housing.csv",
        index=False
    )

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_df.to_csv(
        PROCESSED_DATA_DIR / "train.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DATA_DIR / "test.csv",
        index=False
    )

    print("\nDataset split completed.")
    print(f"Total samples: {len(df)}")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")


def main() -> None:
    df = load_dataset()

    print("\nDataset shape:", df.shape)

    save_dataset(df)

    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()

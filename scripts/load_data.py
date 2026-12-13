"""Load the dataset from disk and clean it."""

import pandas as pd

from config import DATA_PATH


def load_data(path=DATA_PATH):
    """Read the CSV file. Stop with a clear message if the file is missing."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(f"Data file not found: {path}\n"
                         "Put the CSV into the data/ folder (see README).")


def clean_data(df):
    """Drop rows with missing values."""
    cleaned = df.dropna()
    print(f"Removed {len(df) - len(cleaned)} rows with missing values, "
          f"{len(cleaned)} rows left.")
    return cleaned
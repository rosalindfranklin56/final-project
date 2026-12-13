"""Load the dataset from disk and clean it."""

import sys

import pandas as pd

from config import DATA_PATH


def load_data(path=DATA_PATH):
    """Read the CSV file. Stop with a clear message if the file is missing."""
    if not path.exists():
        print(f"Data file not found: {path}")
        print("Download the dataset from Kaggle and put it into the data/ folder.")
        print("See 'How to run' in README.md.")
        sys.exit(1)
    return pd.read_csv(path)


def clean_data(df):
    """Drop rows with missing values and report how many were removed."""
    rows_before = len(df)
    cleaned = df.dropna().reset_index(drop=True)
    removed = rows_before - len(cleaned)
    print(f"Removed {removed} rows with missing values "
          f"({removed / rows_before:.1%}); {len(cleaned)} rows left.")
    return cleaned
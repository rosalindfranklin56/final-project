"""First look at the data: size, types, preview, missing values, categories."""

from config import CATEGORY_COL


def explore(df):
    """Print a short overview of the dataset."""
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nColumn types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isna().sum())
    print(f"\nCategories in {CATEGORY_COL}:")
    print(df[CATEGORY_COL].unique())
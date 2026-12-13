"""Correlation analysis of all numeric column pairs."""

from itertools import combinations

import pandas as pd
from scipy import stats

from config import NUMERIC_COLS, RESULTS_DIR


def correlation_matrix(df):
    """Pearson correlation matrix of all numeric columns."""
    return df[NUMERIC_COLS].corr()


def correlation_tests(df):
    """Pearson r and p-value for every pair of numeric columns, strongest first."""
    rows = []
    for col_a, col_b in combinations(NUMERIC_COLS, 2):
        r, p_value = stats.pearsonr(df[col_a], df[col_b])
        rows.append({"variable_1": col_a, "variable_2": col_b,
                     "r": r, "p_value": p_value})
    table = pd.DataFrame(rows)
    table = table.reindex(table["r"].abs().sort_values(ascending=False).index)
    table.to_csv(RESULTS_DIR / "correlations.csv", index=False)
    return table
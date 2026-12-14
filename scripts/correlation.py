"""Correlation analysis of all numeric column pairs."""

from itertools import combinations
import pandas as pd
from scipy import stats
from config import NUMERIC_COLS, RESULTS_DIR


def correlation_matrix(df):
    """Pearson correlation matrix of all numeric columns."""
    return df[NUMERIC_COLS].corr() # we use this function in plots.py to create a heatmap


def correlation_tests(df):
    """Pearson r and p-value for every pair of numeric columns, strongest first."""
    rows = []
    for variable_1, variable_2 in combinations(NUMERIC_COLS, 2):
        r, p_value = stats.pearsonr(df[variable_1], df[variable_2])
        rows.append({"variable_1": variable_1, "variable_2": variable_2,
                     "r": r, "p_value": p_value})
    table = pd.DataFrame(rows)
    table["absolute_values_r"] = table["r"].abs() # sort by absolute value of r
    table = table.sort_values("absolute_values_r", ascending=False)
    output_path = RESULTS_DIR / "correlations.csv"
    table.to_csv(output_path, index=False)
    return table
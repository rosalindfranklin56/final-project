"""Required questions Q1-Q5."""

import pandas as pd
from config import CATEGORY_COL, HIGH_SCORE, HOURS_COL, ID_COL, SCORE_COL, TOP_N


def q1_summary(df):
    """Q1: min, max, mean and median of the final exam score."""
    stats = df[SCORE_COL].describe()
    return {
        "min": stats["min"],
        "max": stats["max"],
        "mean": stats["mean"],
        "median": stats["50%"],
    }


def q2_top_bottom(df, n=TOP_N):
    """Q2: the n students with the highest and the lowest exam score."""
    columns = [ID_COL, SCORE_COL, HOURS_COL, CATEGORY_COL]
    ranked = df.sort_values(SCORE_COL, ascending=False)[columns]
    top = ranked.head(n)
    bottom = ranked.tail(n)
    return top, bottom


def q3_by_category(df):
    """Q3: number of students and mean exam score in each AI usage group."""
    mean_score = df.groupby(CATEGORY_COL)[SCORE_COL].mean()
    n_students = df[CATEGORY_COL].value_counts()
    summary = pd.DataFrame({"count": n_students, "mean": mean_score})
    summary = summary.sort_values("mean", ascending=False)
    return summary


def q4_high_scorers(df, threshold=HIGH_SCORE):
    """Q4: students with a score of at least `threshold`, and their share in %."""
    high = df[df[SCORE_COL] >= threshold]
    percent = len(high) / len(df) * 100
    return high, percent


def q5_correlation(df):
    """Q5: Pearson correlation between study hours and exam score."""
    return df[HOURS_COL].corr(df[SCORE_COL])
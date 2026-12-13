"""Own question 1: do exam scores differ between AI usage groups?

Steps:
1. Describe the groups (count, mean, standard deviation, variance).
2. Check equality of variances with Levene's test and the variance ratio.
3. Compare the means: classic ANOVA if variances are equal,
   Welch's ANOVA if they are not.
4. Find which pairs of groups differ (Tukey HSD) and measure the effect size.
"""

import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

from config import ALPHA, CATEGORY_COL, SCORE_COL


def _scores_by_group(df):
    """Return a list of Series: exam scores of each AI usage group."""
    return [group[SCORE_COL] for _, group in df.groupby(CATEGORY_COL)]


def group_descriptives(df):
    """Count, mean, standard deviation and variance of scores per group."""
    return df.groupby(CATEGORY_COL)[SCORE_COL].agg(["count", "mean", "std", "var"])


def levene_test(df):
    """Levene's test. H0: all groups have the same variance."""
    return stats.levene(*_scores_by_group(df))


def variance_ratio(df):
    """Largest group variance divided by the smallest (rule of thumb: < 2 is fine)."""
    variances = df.groupby(CATEGORY_COL)[SCORE_COL].var()
    return variances.max() / variances.min()


def classic_anova(df):
    """One-way ANOVA. Assumes equal variances. H0: all group means are equal."""
    return stats.f_oneway(*_scores_by_group(df))


def welch_anova(df):
    """Welch's ANOVA. Does not assume equal variances. H0: all group means are equal."""
    return anova_oneway(df[SCORE_COL], df[CATEGORY_COL], use_var="unequal")


def compare_means(df, alpha=ALPHA):
    """Choose the ANOVA by Levene's test and return (test name, result)."""
    equal_variances = levene_test(df).pvalue >= alpha
    if equal_variances:
        return "Classic ANOVA", classic_anova(df)
    return "Welch ANOVA", welch_anova(df)


def tukey_posthoc(df):
    """Tukey HSD: compare every pair of groups, corrected for multiple tests."""
    names = sorted(df[CATEGORY_COL].unique())
    groups = [df.loc[df[CATEGORY_COL] == name, SCORE_COL] for name in names]
    result = stats.tukey_hsd(*groups)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rows.append({"group_1": names[i], "group_2": names[j],
                         "mean_diff": result.statistic[i, j],
                         "p_value": result.pvalue[i, j]})
    return pd.DataFrame(rows)


def eta_squared(df):
    """Effect size: share of score variance explained by the AI usage group."""
    grand_mean = df[SCORE_COL].mean()
    ss_total = ((df[SCORE_COL] - grand_mean) ** 2).sum()
    group_stats = df.groupby(CATEGORY_COL)[SCORE_COL].agg(["count", "mean"])
    ss_between = (group_stats["count"] * (group_stats["mean"] - grand_mean) ** 2).sum()
    return ss_between / ss_total
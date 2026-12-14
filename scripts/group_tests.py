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
from config import ALPHA, CATEGORY_COL, MAX_VARIANCE_RATIO, SCORE_COL
from itertools import combinations

def get_group_names(df):
    """Names of the AI usage groups in alphabetical order."""
    group_names = df[CATEGORY_COL].unique()
    return sorted(group_names)


def get_scores_by_group(df):
    """List with the exam scores of each group, in the same order as get_group_names."""
    group_names = get_group_names(df)
    scores_by_group = []
    for group_name in group_names:
        # True for students of this group, False for everyone else
        is_in_group = df[CATEGORY_COL] == group_name
        students_in_group = df[is_in_group]
        group_scores = students_in_group[SCORE_COL]
        scores_by_group.append(group_scores)
    return scores_by_group


def group_descriptives(df):
    """Count, mean, standard deviation and variance of scores per group."""
    scores = df.groupby(CATEGORY_COL)[SCORE_COL]
    summary = pd.DataFrame({
        "count": df[CATEGORY_COL].value_counts(),
        "mean": scores.mean(),
        "std": scores.std(),
        "var": scores.var(),
    })
    return summary


def levene_test(df):
    """Levene's test. H0: all groups have the same variance."""
    scores_by_group = get_scores_by_group(df)
    # * passes each group as a separate argument: levene(group1, group2, ...)
    return stats.levene(*scores_by_group)


def variance_ratio(df):
    """Largest group variance divided by the smallest (rule of thumb: < 2 is fine)."""
    variances = df.groupby(CATEGORY_COL)[SCORE_COL].var()
    largest_var = variances.max()
    smallest_var = variances.min()
    if smallest_var == 0:
        return float("inf")
    else:
        return largest_var / smallest_var


def classic_anova(df):
    """One-way ANOVA. Assumes equal variances. H0: all group means are equal."""
    scores_by_group = get_scores_by_group(df)
    return stats.f_oneway(*scores_by_group)


def welch_anova(df):
    """Welch's ANOVA. Does not assume equal variances. H0: all group means are equal."""
    scores_by_group = get_scores_by_group(df)
    return stats.f_oneway(*scores_by_group, equal_var=False)


def compare_means(df, alpha=ALPHA, max_ratio=MAX_VARIANCE_RATIO):
    """Choose the ANOVA by Levene's test and the variance ratio.

    Welch's ANOVA only if variances differ BOTH statistically (Levene)
    AND practically (ratio >= max_ratio). Otherwise classic ANOVA.
    """
    levene_result = levene_test(df)
    ratio = variance_ratio(df)
    variances_differ_statistically = levene_result.pvalue < alpha
    variances_differ_practically = ratio >= max_ratio

    if variances_differ_statistically and variances_differ_practically:
        return "Welch ANOVA", welch_anova(df)
    else:
        return "Classic ANOVA", classic_anova(df)


def tukey_posthoc(df):
    """Tukey HSD: compare every pair of groups, corrected for multiple tests."""
    group_names = get_group_names(df)
    scores_by_group = get_scores_by_group(df)
    result = stats.tukey_hsd(*scores_by_group)
    rows = []
    # every pair of group numbers once: (0, 1), (0, 2), ..., (2, 3)
    number_of_groups = len(group_names)
    for first_group, second_group in combinations(range(number_of_groups), 2):
        rows.append({
            "group_1": group_names[first_group],
            "group_2": group_names[second_group],
            "mean_diff": result.statistic[first_group][second_group],
            "p_value": result.pvalue[first_group][second_group],
        })
    return pd.DataFrame(rows)


def eta_squared(df):
    """Effect size: share of score variance explained by the AI usage group.

    eta^2 = variation between groups / total variation (from 0 to 1)
    """
    all_scores = df[SCORE_COL]
    overall_mean = all_scores.mean()

    # Total variation: how far every student is from the overall mean
    total_variation = ((all_scores - overall_mean) ** 2).sum()

    # Variation between groups: how far each group mean is from the overall mean,
    # weighted by the number of students in the group
    between_groups = 0
    for group_scores in get_scores_by_group(df):
        group_size = len(group_scores)
        group_mean = group_scores.mean()
        between_groups = between_groups + group_size * (group_mean - overall_mean) ** 2

    return between_groups / total_variation
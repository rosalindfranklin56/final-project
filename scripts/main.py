"""Run the whole analysis: python scripts/main.py"""

from config import ALPHA, HIGH_SCORE, RESULTS_DIR
from explore import explore
from load_data import clean_data, load_data
import correlation
import group_tests
import plots
import questions as q
import regression


def run_questions(df):
    """Answer the required questions Q1-Q5."""
    print("\n--- Q1: exam score summary ---")
    for name, value in q.q1_summary(df).items():
        print(f"{name}: {value:.2f}")

    print("\n--- Q2: top and bottom students ---")
    top, bottom = q.q2_top_bottom(df)
    print("Top:\n", top.to_string(index=False))
    print("Bottom:\n", bottom.to_string(index=False))

    print("\n--- Q3: students and mean score per AI usage group ---")
    q3_table = q.q3_by_category(df)
    print(q3_table.round(2))

    print("\n--- Q4: high scorers ---")
    students_with_high_score, percent = q.q4_high_scorers(df)
    print(f"{len(students_with_high_score)} students ({percent:.1f}%) scored {HIGH_SCORE} or more")

    print("\n--- Q5: study hours vs exam score ---")
    print(f"Pearson r = {q.q5_correlation(df):.2f}")
    return q3_table


def run_correlations(df):
    """Correlation matrix and tests for all numeric pairs."""
    print("\n--- Correlations between all numeric pairs ---")
    print(correlation.correlation_tests(df).round(4).to_string(index=False))
    return correlation.correlation_matrix(df)


def run_group_tests(df):
    """Own question 1: compare exam scores between AI usage groups."""
    print("\n--- Own question 1: do AI usage groups differ? ---")
    print(group_tests.group_descriptives(df).round(2))

    levene = group_tests.levene_test(df)
    equal = "equal" if levene.pvalue >= ALPHA else "NOT equal"
    print(f"\nLevene: W = {levene.statistic:.2f}, p = {levene.pvalue:.3g} "
          f"-> variances are {equal}")
    print(f"Variance ratio (max / min) = {group_tests.variance_ratio(df):.2f}")

    test_name, result = group_tests.compare_means(df)
    verdict = "differ" if result.pvalue < ALPHA else "do not differ"
    print(f"{test_name}: F = {result.statistic:.2f}, p = {result.pvalue:.3g} "
          f"-> group means {verdict}")
    print(f"Eta squared = {group_tests.eta_squared(df):.3f}")
    print("Tukey HSD pairwise comparisons:")
    print(group_tests.tukey_posthoc(df).round(4).to_string(index=False))


def run_simple_regressions(df):
    """Simple linear regression of the score on each numeric predictor."""
    print("\n--- Own question 2a: simple linear regressions ---")
    table = regression.simple_regressions(df)
    print(table.round(4).to_string(index=False))
    return table


def run_regression(df):
    """Own question 2: multiple linear regression."""
    print("\n--- Own question 2b: multiple linear regression ---")
    model = regression.fit_regression(df)
    print(regression.coefficients_table(model).round(4).to_string())
    print(f"R-squared = {model.rsquared:.3f}, adjusted = {model.rsquared_adj:.3f}")
    print(f"Full summary saved to {regression.save_summary(model)}")
    return model


def make_plots(df, q3_table, corr, simple_table, model):
    """Draw and save all plots."""
    plots.plot_score_histogram(df)
    plots.plot_mean_by_group(q3_table)
    plots.plot_hours_vs_score(df)
    plots.plot_correlation_heatmap(corr)
    plots.plot_boxplot_by_group(df)
    plots.plot_simple_regressions(df, simple_table)
    plots.plot_residuals(model)
    plots.plot_qq(model)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    explore(df)
    df = clean_data(df)

    q3_table = run_questions(df)
    corr = run_correlations(df)
    run_group_tests(df)
    simple_table = run_simple_regressions(df)
    model = run_regression(df)

    make_plots(df, q3_table, corr, simple_table, model)
    print(f"\nAll results and plots saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
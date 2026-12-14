"""Run the whole analysis from the project root: python scripts/main.py"""

from config import ALPHA, HIGH_SCORE, RESULTS_DIR
from explore import explore
from load_data import clean_data, load_data
import correlation
import group_tests
import plots
import questions
import regression


# ---------- Required questions Q1-Q5 ----------

def run_q1(df):
    print("\n--- Q1: exam score summary ---")
    summary = questions.q1_summary(df)
    for statistic_name, value in summary.items():
        print(f"{statistic_name}: {value:.2f}")


def run_q2(df):
    print("\n--- Q2: top and bottom students ---")
    top_students, bottom_students = questions.q2_top_bottom(df)
    print("Top:\n", top_students.to_string(index=False))
    print("Bottom:\n", bottom_students.to_string(index=False))


def run_q3(df):
    print("\n--- Q3: students and mean score per AI usage group ---")
    q3_table = questions.q3_by_category(df)
    print(q3_table.round(2))
    return q3_table  # needed later for the bar chart


def run_q4(df):
    print("\n--- Q4: high scorers ---")
    students_with_high_score, percent = questions.q4_high_scorers(df)
    number_of_students = len(students_with_high_score)
    print(f"{number_of_students} students ({percent:.1f}%) scored {HIGH_SCORE} or more")


def run_q5(df):
    print("\n--- Q5: study hours vs exam score ---")
    r = questions.q5_correlation(df)
    print(f"Pearson r = {r:.2f}")


# ---------- Correlations ----------

def run_correlations(df):
    print("\n--- Correlations between all numeric pairs ---")
    tests_table = correlation.correlation_tests(df)
    print(tests_table.round(4).to_string(index=False))

    corr_matrix = correlation.correlation_matrix(df)
    return corr_matrix  # needed later for the heatmap


# ---------- Own question 1: compare AI usage groups ----------

def run_group_tests(df):
    print("\n--- Own question 1: do AI usage groups differ? ---")

    # Descriptive statistics of each group
    descriptives = group_tests.group_descriptives(df)
    print(descriptives.round(2))

    # Are the variances equal?
    levene = group_tests.levene_test(df)
    if levene.pvalue >= ALPHA:
        variances_text = "equal"
    else:
        variances_text = "NOT equal"
    print(f"\nLevene: W = {levene.statistic:.2f}, p = {levene.pvalue:.3g} "
          f"-> variances are {variances_text}")

    ratio = group_tests.variance_ratio(df)
    print(f"Variance ratio (max / min) = {ratio:.2f}")

    # Are the means equal? (classic or Welch ANOVA)
    test_name, anova = group_tests.compare_means(df)
    if anova.pvalue < ALPHA:
        means_text = "differ"
    else:
        means_text = "do not differ"
    print(f"{test_name}: F = {anova.statistic:.2f}, p = {anova.pvalue:.3g} "
          f"-> group means {means_text}")

    # How big is the effect?
    eta = group_tests.eta_squared(df)
    print(f"Eta squared = {eta:.3f}")

    # Which pairs of groups differ?
    print("Tukey HSD pairwise comparisons:")
    tukey_table = group_tests.tukey_posthoc(df)
    print(tukey_table.round(4).to_string(index=False))


# ---------- Own question 2: regressions ----------

def run_simple_regressions(df):
    print("\n--- Own question 2a: simple linear regressions ---")
    simple_table = regression.simple_regressions(df)
    print(simple_table.round(4).to_string(index=False))
    return simple_table  # needed later for the plot


def run_multiple_regression(df):
    print("\n--- Own question 2b: multiple linear regression ---")
    model = regression.fit_regression(df)

    coefficients = regression.coefficients_table(model)
    print(coefficients.round(4).to_string())
    print(f"R-squared = {model.rsquared:.3f}, adjusted = {model.rsquared_adj:.3f}")

    summary_path = regression.save_summary(model)
    print(f"Full summary saved to {summary_path}")
    return model  # needed later for residual plots


# ---------- Plots ----------

def make_plots(df, q3_table, corr_matrix, simple_table, model):
    plots.plot_score_histogram(df)
    plots.plot_mean_by_group(q3_table)
    plots.plot_hours_vs_score(df)
    plots.plot_correlation_heatmap(corr_matrix)
    plots.plot_boxplot_by_group(df)
    plots.plot_simple_regressions(df, simple_table)
    plots.plot_residuals(model)
    plots.plot_qq(model)


# ---------- Main program ----------

def run_whole_analysis():
    # 1. Make sure the results/ folder exists
    RESULTS_DIR.mkdir(exist_ok=True)

    # 2. Load, look at and clean the data
    df = load_data()
    explore(df)
    df = clean_data(df)

    # 3. Required questions
    run_q1(df)
    run_q2(df)
    q3_table = run_q3(df)
    run_q4(df)
    run_q5(df)

    # 4. Own research
    corr_matrix = run_correlations(df)
    run_group_tests(df)
    simple_table = run_simple_regressions(df)
    model = run_multiple_regression(df)

    # 5. Plots
    make_plots(df, q3_table, corr_matrix, simple_table, model)
    print(f"\nAll results and plots saved to {RESULTS_DIR}")


# Run main() only when this file is started directly, not when it is imported
if __name__ == "__main__":
    run_whole_analysis()
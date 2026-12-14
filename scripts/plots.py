"""All plots. Every function saves one .png file into results/."""

import matplotlib
matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
from scipy import stats

from config import HOURS_COL, RESULTS_DIR, SCORE_COL
from group_tests import get_group_names, get_scores_by_group

SCORE_LABEL = "Final exam score (points)"
PREDICTOR_LABELS = {
    "Study_Hours_Per_Day": "Study hours per day (h)",
    "Attendance_Percentage": "Attendance (%)",
    "AI_Tools_Usage_Hours": "AI tools usage per day (h)",
    "Sleep_Hours_Per_Night": "Sleep per night (h)",
    "Previous_GPA": "Previous GPA (2-4 scale)",
}


def _save(fig, filename):
    """Save a figure into results/ and close it."""
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)


def plot_score_histogram(df):
    """Histogram: distribution of exam scores."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df[SCORE_COL], bins=30, edgecolor="white")
    ax.set_title("Distribution of final exam scores")
    ax.set_xlabel(SCORE_LABEL)
    ax.set_ylabel("Number of students")
    _save(fig, "score_histogram.png")


def plot_mean_by_group(q3_table):
    """Bar chart: mean exam score per AI usage group (result of Q3)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(q3_table.index, q3_table["mean"])
    ax.set_title("Mean exam score by AI usage purpose")
    ax.set_xlabel("AI usage purpose")
    ax.set_ylabel("Mean final exam score (points)")
    ax.tick_params(axis="x", rotation=15)
    _save(fig, "mean_score_by_group.png")


def plot_hours_vs_score(df):
    """Scatter plot: study hours vs exam score (Q5)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df[HOURS_COL], df[SCORE_COL], s=8, alpha=0.4)
    ax.set_title("Study hours vs final exam score")
    ax.set_xlabel("Study hours per day (h)")
    ax.set_ylabel(SCORE_LABEL)
    _save(fig, "hours_vs_score.png")


def plot_correlation_heatmap(corr):
    """Heatmap of the correlation matrix with r written in each cell."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    labels = [name.replace("_", " ") for name in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Pearson r")
    ax.set_title("Correlation between numeric variables")
    _save(fig, "correlation_heatmap.png")


def plot_boxplot_by_group(df):
    """Box plot: distribution of exam scores in each AI usage group."""
    names = get_group_names(df)
    scores_by_group = get_scores_by_group(df)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(scores_by_group, tick_labels=names)
    ax.set_title("Exam scores by AI usage purpose")
    ax.set_xlabel("AI usage purpose")
    ax.set_ylabel(SCORE_LABEL)
    ax.tick_params(axis="x", rotation=15)
    _save(fig, "score_boxplot_by_group.png")


def plot_simple_regressions(df, table):
    """One scatter plot with a fitted line for each simple regression."""
    n_plots = len(table)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    for ax, (_, row) in zip(axes, table.iterrows()):
        x = df[row["predictor"]]
        ax.scatter(x, df[SCORE_COL], s=5, alpha=0.3)
        x_line = [x.min(), x.max()]
        y_line = [row["intercept"] + row["slope"] * value for value in x_line]
        ax.plot(x_line, y_line, color="red", linewidth=2)
        ax.set_title(f"R² = {row['r_squared']:.3f}, slope = {row['slope']:.2f}")
        ax.set_xlabel(PREDICTOR_LABELS[row["predictor"]])
        ax.set_ylabel(SCORE_LABEL)
    for ax in axes[n_plots:]:
        ax.set_visible(False)  # hide empty panels
    fig.suptitle("Simple linear regressions of the final exam score")
    _save(fig, "simple_regressions.png")


def plot_residuals(model):
    """Residuals vs fitted values: checks linearity and equal variance."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(model.fittedvalues, model.resid, s=8, alpha=0.4)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Regression residuals vs fitted values")
    ax.set_xlabel("Fitted exam score (points)")
    ax.set_ylabel("Residual (points)")
    _save(fig, "regression_residuals.png")


def plot_qq(model):
    """Q-Q plot of residuals: checks that residuals are normally distributed."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    stats.probplot(model.resid, dist="norm", plot=ax)
    ax.set_title("Q-Q plot of regression residuals")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Residual quantiles (points)")
    _save(fig, "regression_qq.png")
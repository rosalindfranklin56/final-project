"""Own question 2: simple and multiple linear regression of the exam score."""

import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import CATEGORY_COL, NUMERIC_COLS, REFERENCE_GROUP, RESULTS_DIR, SCORE_COL


def predictor_columns():
    """All numeric columns except the response (exam score)."""
    return [col for col in NUMERIC_COLS if col != SCORE_COL]


def simple_regression(df, predictor):
    """Simple linear regression: score = intercept + slope * predictor."""
    return stats.linregress(df[predictor], df[SCORE_COL])


def simple_regressions(df):
    """One simple regression per numeric predictor, sorted by R-squared."""
    rows = []
    for predictor in predictor_columns():
        result = simple_regression(df, predictor)
        rows.append({
            "predictor": predictor,
            "slope": result.slope,
            "intercept": result.intercept,
            "r_squared": result.rvalue ** 2,
            "p_value": result.pvalue,
        })
    table = pd.DataFrame(rows).sort_values("r_squared", ascending=False)
    table.to_csv(RESULTS_DIR / "simple_regressions.csv", index=False)
    return table


def build_formula():
    """Formula: score ~ all other numeric columns + AI usage group (dummy coded)."""
    predictors = predictor_columns()
    category = f'C({CATEGORY_COL}, Treatment("{REFERENCE_GROUP}"))'
    return f"{SCORE_COL} ~ " + " + ".join(predictors + [category])


def fit_regression(df):
    """Fit an ordinary least squares (OLS) model."""
    return smf.ols(build_formula(), data=df).fit()


def save_summary(model):
    """Write the full statsmodels summary to results/regression_summary.txt."""
    path = RESULTS_DIR / "regression_summary.txt"
    path.write_text(model.summary().as_text())
    return path


def _short_name(term):
    """Shorten dummy names: 'C(AI_Usage_Purpose, ...)[T.Summarization]' -> 'AI: Summarization'."""
    if "[T." not in term:
        return term
    group = term.split("[T.")[1].rstrip("]")
    return f"AI: {group}"


def coefficients_table(model):
    """Coefficients with 95% confidence intervals and p-values."""
    conf_int = model.conf_int()
    table = pd.DataFrame({
        "coef": model.params,
        "ci_low": conf_int[0],
        "ci_high": conf_int[1],
        "p_value": model.pvalues,
    })
    table.index = [_short_name(name) for name in table.index]
    table.to_csv(RESULTS_DIR / "regression_coefficients.csv")
    return table
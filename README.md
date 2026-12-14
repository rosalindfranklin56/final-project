**Oral exam date:** 18 December

# Study habits, AI use and final exam scores

Final project for *Programming and Computing Basics* (KSE, 2026).

**Main question:** what is related to a student's final exam score, and does it matter
*how* a student uses AI tools?

## Data

- **Source:** [Student Study Habits & AI Impact on Grades](https://www.kaggle.com/datasets/engammaratef/student-study-habits-and-ai-impact-on-grades) (Kaggle), downloaded on 13 December 2026.
- **File:** `data/student_study_habits_ai_impact.csv` (278 KB, included in the repository, so no internet is needed).
- **One row = one student.** 5000 rows, 8 columns, no duplicate rows.
- The dataset is most likely synthetic (generated), so the results describe this dataset, not real students.

| Column | Meaning | Type |
|---|---|---|
| `Student_ID` | student identifier (S00001 …) | text |
| `Study_Hours_Per_Day` | hours of study per day | number (0 – 11.6) |
| `Attendance_Percentage` | class attendance, % | number (40 – 100) |
| `AI_Tools_Usage_Hours` | hours of AI tool use per day | number (0 – 6) |
| `AI_Usage_Purpose` | why the student uses AI: Concept Understanding, Summarization, Direct Assignment Solving, Not Used | category |
| `Sleep_Hours_Per_Night` | hours of sleep per night | number (4 – 10) |
| `Previous_GPA` | GPA before the exam | number (2.0 – 4.0) |
| `Final_Exam_Score` | final exam score | number (32.2 – 100) |

**Missing values:** five numeric columns have 75 missing values each (`Final_Exam_Score` has none).
367 rows (7.3 %) have at least one missing value. I removed these rows with `dropna()`, which leaves
**4633 students**. That is still plenty of data, and removing rows does not invent values.

Check: students in the "Not Used" group always have `AI_Tools_Usage_Hours = 0`, so the data are consistent.

## How to run

From a fresh clone (Python 3.11):

```bash
git clone https://github.com/rosalindfranklin56/final-project.git
cd final-project

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python scripts/main.py
```

The program prints all answers in the terminal and saves plots and tables into `results/`.
If the data file is missing, it stops with a message explaining where to put it.

## Project structure

```
final-project/
├── data/                      raw data (CSV)
├── scripts/
│   ├── config.py              paths, column names, parameters (alpha, thresholds)
│   ├── load_data.py           load the CSV, remove rows with missing values
│   ├── explore.py             first look: shape, types, head, missing values
│   ├── questions.py           required questions Q1–Q5
│   ├── correlation.py         correlations between all numeric pairs
│   ├── group_tests.py         own question 1: Levene, ANOVA, Tukey HSD, eta squared
│   ├── regression.py          own question 2: simple and multiple linear regression
│   ├── plots.py               all plots
│   └── main.py                runs the whole analysis
├── results/                   plots (.png) and tables (.csv, .txt)
├── requirements.txt
└── README.md
```

## Required questions

### Q1. What are the min, max, mean and median exam scores?

| min | max | mean | median |
|---|---|---|---|
| 32.20 | 100.00 | 69.65 | 69.55 |

The mean and median are almost equal, so the scores are roughly symmetric around 70 points.

![Distribution of exam scores](results/score_histogram.png)

### Q2. Which 3 students have the highest and the lowest scores?

| | Student | Score | Study hours / day | AI usage |
|---|---|---|---|---|
| Top | S02507 | 100.0 | 9.81 | Concept Understanding |
| Top | S00285 | 100.0 | 8.34 | Not Used |
| Top | S00210 | 100.0 | 11.43 | Not Used |
| Bottom | S00521 | 32.82 | 1.50 | Direct Assignment Solving |
| Bottom | S03478 | 32.79 | 0.71 | Not Used |
| Bottom | S00669 | 32.20 | 0.00 | Direct Assignment Solving |

The best students study 8–11 hours a day, the weakest 0–1.5 hours.
Note: several dozen students have exactly 100 points, so which three appear in the top depends on their order in the file.

### Q3. How many students are in each AI usage group, and what is their mean score?

| AI usage purpose | Students | Mean score |
|---|---|---|
| Concept Understanding | 1807 | 72.96 |
| Summarization | 1078 | 69.63 |
| Not Used | 993 | 66.53 |
| Direct Assignment Solving | 755 | 65.88 |

Students who use AI to understand concepts have the highest mean score; students who let AI solve
assignments for them have the lowest, even slightly below students who do not use AI at all.

![Mean exam score by AI usage purpose](results/mean_score_by_group.png)

### Q4. How many students scored 80 points or more?

**884 students (19.1 %)** scored 80 or more.

### Q5. How are study hours and exam score related?

Pearson **r = 0.81**: a strong positive relationship. Students who study more get higher scores.

![Study hours vs exam score](results/hours_vs_score.png)

## Correlations between all numeric variables

All five variables are positively correlated with the exam score, but only study hours strongly:

| Variable | r with exam score |
|---|---|
| Study hours per day | 0.81 |
| Previous GPA | 0.23 |
| Attendance | 0.23 |
| AI tools usage hours | 0.15 |
| Sleep hours | 0.09 |

All five are statistically significant (p < 0.05). None of the 10 pairs **between** the predictors is
significant (all |r| < 0.03), so the predictors are almost independent of each other.
Full table: `results/correlations.csv`.

![Correlation heatmap](results/correlation_heatmap.png)

## Own question 1: do exam scores differ between AI usage groups?

1. **Equal variances?** Levene's test: W = 6.58, p = 0.0002, so the variances are statistically different.
   But the largest variance is only 1.32 times the smallest (rule of thumb: below 2 is fine), and Levene
   detects even tiny differences with 4633 students. The program uses Welch's ANOVA only if both checks
   say the variances differ, so here it uses the classic ANOVA. (Welch's ANOVA gives the same conclusion: F = 99.55.)
2. **One-way ANOVA:** F = 101.43, p ≈ 1.4·10⁻⁶³, so the mean scores of the groups differ.
3. **Effect size:** η² = 0.062, so the AI usage group explains about 6 % of the variation in scores (a moderate effect).
4. **Which groups differ? (Tukey HSD)**

| Group 1 | Group 2 | Difference in means | p |
|---|---|---|---|
| Concept Understanding | Direct Assignment Solving | +7.08 | < 0.001 |
| Concept Understanding | Not Used | +6.42 | < 0.001 |
| Concept Understanding | Summarization | +3.32 | < 0.001 |
| Direct Assignment Solving | Not Used | −0.65 | 0.64 |
| Direct Assignment Solving | Summarization | −3.75 | < 0.001 |
| Not Used | Summarization | −3.10 | < 0.001 |

**Answer:** yes. All pairs differ except "Direct Assignment Solving" and "Not Used": letting AI solve
assignments is associated with the same scores as not using AI at all. Using AI to understand concepts
is associated with the highest scores.

![Exam scores by AI usage purpose](results/score_boxplot_by_group.png)

## Own question 2: which factors are related to the exam score when taken together?

### a) Simple linear regressions (one predictor at a time)

| Predictor | Slope | R² |
|---|---|---|
| Study hours per day | +5.40 points per hour | 0.659 |
| Previous GPA | +6.35 points per GPA point | 0.054 |
| Attendance | +0.24 points per % | 0.052 |
| AI tools usage hours | +1.34 points per hour | 0.024 |
| Sleep hours | +1.02 points per hour | 0.009 |

![Simple linear regressions](results/simple_regressions.png)

### b) Multiple linear regression (all predictors together)

`Final_Exam_Score ~ Study_Hours_Per_Day + Attendance_Percentage + AI_Tools_Usage_Hours + Sleep_Hours_Per_Night + Previous_GPA + AI_Usage_Purpose`
("Not Used" is the reference group.)

| Term | Coefficient | 95 % CI |
|---|---|---|
| Study hours per day | +5.43 | 5.35 – 5.50 |
| Previous GPA | +6.71 | 6.40 – 7.01 |
| Attendance (%) | +0.24 | 0.23 – 0.26 |
| AI tools usage hours | +1.01 | 0.89 – 1.12 |
| Sleep hours | +0.91 | 0.78 – 1.03 |
| AI: Concept Understanding (vs Not Used) | +4.28 | 3.87 – 4.69 |
| AI: Summarization (vs Not Used) | +1.38 | 0.95 – 1.81 |
| AI: Direct Assignment Solving (vs Not Used) | −3.35 | −3.84 – −2.86 |

All coefficients are significant (p < 0.001). **R² = 0.853**: together the predictors explain 85 % of the
variation in scores, compared with 66 % for study hours alone. Full output: `results/regression_summary.txt`.

**Answer:** study hours matter most, but every other factor adds a little. Even for students with the same
study hours, GPA, attendance and sleep, using AI for concept understanding is associated with +4.3 points
and using it to solve assignments with −3.3 points compared with not using AI.
The slopes in the simple and multiple regressions are almost the same, because the predictors are almost
uncorrelated with each other.

**Model checks:**

![Residuals vs fitted values](results/regression_residuals.png)
![Q-Q plot of residuals](results/regression_qq.png)

The residuals are spread evenly around zero and follow the normal line well. The diagonal edge on the
right of the residual plot comes from the 100-point maximum: the model can predict more than 100, but
real scores cannot go above it.

## Conclusions

1. **Study time is the strongest factor:** about +5.4 points for every extra hour of study per day (r = 0.81).
2. **How students use AI matters more than whether they use it.** Using AI to understand concepts is
   associated with the highest scores; using it to solve assignments is associated with scores no better
   than not using AI at all. This holds even after accounting for study hours and the other factors.
3. Previous GPA, attendance, AI usage hours and sleep have small but significant positive effects.
4. All factors together explain 85 % of the variation in exam scores.

## Limitations

- **Synthetic data:** the dataset is most likely generated, so the patterns may not hold for real students.
- **Correlation, not causation:** the data are observational. For example, motivated students may both study
  more and use AI for understanding; the analysis cannot show that one causes the other.
- **Score ceiling:** several dozen students have exactly 100 points, which slightly distorts the linear model at the top.
- **Removed rows:** 7.3 % of students were removed because of missing values.
- **Large sample:** with 4633 students even very weak effects (e.g. sleep, r = 0.09) are statistically
  significant, so I also report effect sizes (r, R², η²).
- **Unequal variances:** Tukey HSD assumes equal variances; the difference here is small (ratio 1.32),
  but the Games-Howell test would be the stricter choice.

## Problems I ran into

- VS Code used the Python interpreter of another project's virtual environment, so `scipy` was "not found".
  Fixed by selecting `.venv` of this project as the interpreter.
- `pip freeze > requirements.txt` overwrote the file while it was open in VS Code, which caused a save conflict.
- Choosing between classic and Welch's ANOVA: Levene's test was significant only because of the large sample,
  so I added the variance ratio as a second, practical check.

"""Project settings: file paths, column names and analysis parameters."""

from pathlib import Path

# Paths (built from this file's location, so they work from any folder)
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "student_study_habits_ai_impact.csv"
RESULTS_DIR = ROOT / "results"

# Column names
ID_COL = "Student_ID"
SCORE_COL = "Final_Exam_Score"
HOURS_COL = "Study_Hours_Per_Day"
CATEGORY_COL = "AI_Usage_Purpose"
NUMERIC_COLS = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "Final_Exam_Score",
]

# Analysis parameters
ALPHA = 0.05
HIGH_SCORE = 80
TOP_N = 3
REFERENCE_GROUP = "Not Used"
MAX_VARIANCE_RATIO = 2  # rule of thumb: variances are "similar enough" below this
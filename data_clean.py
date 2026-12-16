import numpy as np
import pandas as pd

def clean_data(df):

    # Create a copy of the original dataset
    df = df.copy()

    # 1. Remove unnecessary spaces from column names
    df.columns = df.columns.str.strip()

    # 2. Remove duplicate records
    df = df.drop_duplicates()

    # 3. Remove duplicate Student IDs
    df = df.drop_duplicates(subset="Student ID", keep="first")

    # 4. Clean text columns
    text_columns = ["Student Name", "Gender"]

    for col in text_columns:
        df[col] = df[col].astype("string").str.strip()

    # Standardize Gender values
    df["Gender"] = df["Gender"].str.title()

    # 5. Convert numerical columns into numeric format
    numeric_columns = [
        "Student ID",
        "Age",
        "Attendance Percentage",
        "Assignment Marks",
        "Quiz Marks",
        "Midterm Marks",
        "Final Exam Marks",
        "Study Hours Per Day"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6. Remove records without Student ID
    df = df.dropna(subset=["Student ID"])

    # 7. Handle invalid attendance values
    df.loc[
        (df["Attendance Percentage"] < 0) |
        (df["Attendance Percentage"] > 100),
        "Attendance Percentage"
    ] = np.nan

    # 8. Handle invalid marks
    marks_limits = {
        "Assignment Marks": 20,
        "Quiz Marks": 10,
        "Midterm Marks": 30,
        "Final Exam Marks": 40
    }

    for col, maximum in marks_limits.items():

        df.loc[
            (df[col] < 0) | (df[col] > maximum),
            col
        ] = np.nan

    # 9. Handle invalid age and study hours
    df.loc[
        (df["Age"] < 15) | (df["Age"] > 100),
        "Age"
    ] = np.nan

    df.loc[
        (df["Study Hours Per Day"] < 0) |
        (df["Study Hours Per Day"] > 24),
        "Study Hours Per Day"
    ] = np.nan

    # 10. Fill missing numerical values with median
    for col in numeric_columns[1:]:
        df[col] = df[col].fillna(df[col].median())

    # 11. Handle missing text values
    df["Student Name"] = df["Student Name"].fillna("Unknown")
    df["Gender"] = df["Gender"].fillna("Unknown")

    # 12. Recalculate Total Marks
    df["Total Marks"] = (
        df["Assignment Marks"] +
        df["Quiz Marks"] +
        df["Midterm Marks"] +
        df["Final Exam Marks"]
    )

    # 13. Recalculate Performance Category
    def classify_performance(marks):

        if marks >= 75:
            return "Excellent"

        elif marks >= 50:
            return "Average"

        else:
            return "Needs Improvement"

    df["Performance Category"] = (
        df["Total Marks"].apply(classify_performance)
    )

    # 14. Reset index
    df = df.reset_index(drop=True)

    return df

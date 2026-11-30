from pathlib import Path
import pandas as pd


EXPECTED_COLUMNS = (
    "study_hours_per_day",
    "attendance_percentage",
    "previous_gpa",
    "sleep_hours",
    "motivation_level",
    "time_management_score",
    "exam_score",
)


def load_dataset(filepath):
    """Load a student dataset from a CSV file."""

    path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if "exam_score" not in df.columns:
        raise ValueError(
            "Dataset must contain exam_score."
        )

    return df


def inspect_dataset(df):
    """Generate a structural report of the dataset."""

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_expected_columns": [
            column
            for column in EXPECTED_COLUMNS
            if column not in df.columns
        ],
    }



if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Inspect the ExamPredict dataset."
    )

    parser.add_argument(
        "filepath",
        help="Path to the student CSV dataset"
    )

    args = parser.parse_args()

    dataset = load_dataset(args.filepath)
    report = inspect_dataset(dataset)

    print(json.dumps(report, indent=4))

    print("\nFirst five records:")
    print(dataset.head().to_string(index=False))

    print("\nSummary statistics:")
    print(dataset.describe().to_string())
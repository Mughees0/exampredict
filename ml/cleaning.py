from pathlib import Path

import pandas as pd

from ml.dataset import load_dataset, EXPECTED_COLUMNS


NUMERIC_RANGES = {
    "study_hours_per_day": (0, 24),
    "attendance_percentage": (0, 100),
    "previous_gpa": (0, 4),
    "sleep_hours": (0, 24),
    "motivation_level": (1, 10),
    "time_management_score": (1, 10),
    "exam_score": (0, 100),
}


def clean_dataset(df):
    """Clean student records using fixed validation rules."""

    required_columns = {"student_id", *EXPECTED_COLUMNS}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    cleaned = df.copy()

    report = {
        "original_rows": len(cleaned),
        "duplicates_removed": 0,
        "invalid_values": {},
        "invalid_targets_removed": 0,
        "final_rows": 0,
    }

    # Remove exact duplicate records
    report["duplicates_removed"] = int(
        cleaned.duplicated().sum()
    )

    cleaned = cleaned.drop_duplicates()

    # Validate student identifiers
    if cleaned["student_id"].isna().any():
        raise ValueError("Missing student identifiers.")

    if cleaned["student_id"].duplicated().any():
        raise ValueError(
            "Conflicting records share a student ID."
        )

    # Validate numerical attributes
    for column, (minimum, maximum) in NUMERIC_RANGES.items():

        original = cleaned[column]

        values = pd.to_numeric(
            original,
            errors="coerce"
        )

        valid_range = values.between(
            minimum,
            maximum
        )

        invalid = original.notna() & ~valid_range

        report["invalid_values"][column] = int(
            invalid.sum()
        )

        cleaned[column] = values.where(valid_range)

    # Records without a valid target cannot train a model
    report["invalid_targets_removed"] = int(
        cleaned["exam_score"].isna().sum()
    )

    cleaned = cleaned.dropna(
        subset=["exam_score"]
    )

    if cleaned.empty:
        raise ValueError(
            "No valid student records remain."
        )

    cleaned = cleaned.reset_index(drop=True)

    report["final_rows"] = len(cleaned)

    return cleaned, report


def save_dataset(df, filepath):
    """Save cleaned records to a CSV file."""

    path = Path(filepath)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(path, index=False)

    return path


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Clean the ExamPredict dataset."
    )

    parser.add_argument("input")
    parser.add_argument("output")

    args = parser.parse_args()

    raw = load_dataset(args.input)

    cleaned, report = clean_dataset(raw)

    output = save_dataset(
        cleaned,
        args.output
    )

    print(json.dumps(report, indent=4))

    print(f"\nCleaned dataset saved to: {output}")
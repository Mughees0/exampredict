from pathlib import Path
import json

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ml.dataset import load_dataset


TARGET = "exam_score"

EXCLUDED_COLUMNS = (
    "student_id",
    "dropout_risk",
)

CHART_COLUMNS = (
    "exam_score",
    "study_hours_per_day",
    "attendance_percentage",
    "previous_gpa",
)

CATEGORICAL_COLUMNS = (
    "major",
    "part_time_job",
    "study_environment",
    "access_to_tutoring",
)


def calculate_correlations(df):
    """Calculate numerical feature correlations with exam scores."""

    numeric = df.select_dtypes(include="number")

    numeric = numeric.drop(
        columns=list(EXCLUDED_COLUMNS),
        errors="ignore",
    )

    correlations = numeric.corr()[TARGET]

    correlations = correlations.drop(TARGET).dropna()

    return correlations.sort_values(
        key=abs,
        ascending=False,
    )


def analyze_categories(df):
    """Summarize exam scores across categorical groups."""

    results = {}

    for column in CATEGORICAL_COLUMNS:

        if column not in df.columns:
            continue

        summary = (
            df.groupby(column)[TARGET]
            .agg(["count", "mean", "median"])
            .round(3)
            .reset_index()
        )

        results[column] = summary.to_dict(
            orient="records"
        )

    return results


def generate_summary(df):
    """Generate an exploratory analysis report."""

    scores = df[TARGET]

    correlations = calculate_correlations(df)

    return {
        "records": len(df),
        "attributes": len(df.columns),

        "exam_scores": {
            "mean": float(scores.mean()),
            "median": float(scores.median()),
            "minimum": float(scores.min()),
            "maximum": float(scores.max()),
            "standard_deviation": float(scores.std()),

            "perfect_scores": int(
                (scores == 100).sum()
            ),

            "perfect_score_percentage": float(
                (scores == 100).mean() * 100
            ),
        },

        "correlations": correlations.to_dict(),

        "categorical_analysis": analyze_categories(df),
    }


def generate_charts(df, directory):
    """Generate statistical distribution and correlation charts."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.style.use("ggplot")

    for column in CHART_COLUMNS:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(
            df[column].dropna(),
            bins=30,
            edgecolor="white"
        )

        ax.set_title(
            column.replace("_", " ").title()
        )

        ax.set_xlabel(column)
        ax.set_ylabel("Student count")

        fig.tight_layout()

        fig.savefig(
            directory / f"{column}.png",
            dpi=150
        )

        plt.close(fig)

    correlations = calculate_correlations(df)

    fig, ax = plt.subplots(figsize=(10, 8))

    correlations.iloc[::-1].plot.barh(ax=ax)

    ax.set_title("Correlation with Exam Score")
    ax.set_xlabel("Pearson correlation")
    ax.set_xlim(-1, 1)

    fig.tight_layout()

    fig.savefig(
        directory / "correlations.png",
        dpi=150
    )

    plt.close(fig)


def save_report(report, directory):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    path = directory / "analysis.json"

    with path.open("w") as file:
        json.dump(report, file, indent=4)

    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze training dataset."
    )

    parser.add_argument("input")
    parser.add_argument("output")

    args = parser.parse_args()

    dataset = load_dataset(args.input)

    report = generate_summary(dataset)

    generate_charts(dataset, args.output)

    path = save_report(report, args.output)

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {path}")
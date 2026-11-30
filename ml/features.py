import numpy as np
import pandas as pd


TARGET = "exam_score"

NUMERIC_FEATURES = (
    "previous_gpa",
    "motivation_level",
    "study_hours_per_day",
    "exam_anxiety_score",
    "screen_time",
    "stress_level",
    "sleep_hours",
    "exercise_frequency",
    "time_management_score",
    "attendance_percentage",
)

CATEGORICAL_FEATURES = (
    "study_environment",
    "access_to_tutoring",
    "major",
    "part_time_job",
)

OPTIONAL_FEATURES = (
    "exam_anxiety_score",
    "stress_level",
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXCLUDED_FEATURES = (
    "student_id",
    "dropout_risk",
    "exam_score",
)


def get_feature_names(include_previous_gpa=True):
    """Return the selected predictive feature names."""

    return [
        feature
        for feature in FEATURES
        if include_previous_gpa
        or feature != "previous_gpa"
    ]


def select_features(df, include_previous_gpa=True):
    """Select and normalize the predictive attributes."""

    features = get_feature_names(include_previous_gpa)

    missing = [
        feature
        for feature in features
        if feature not in df.columns
        and feature not in OPTIONAL_FEATURES
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    selected = df.reindex(columns=features).copy()

    for column in NUMERIC_FEATURES:

        if column in selected.columns:

            selected[column] = pd.to_numeric(
                selected[column],
                errors="raise"
            ).astype(float)

    for column in CATEGORICAL_FEATURES:

        selected[column] = selected[column].astype(object)

        selected[column] = selected[column].where(
            selected[column].notna(),
            np.nan
        )

    return selected


def separate_features_target(
    df,
    include_previous_gpa=True
):
    """Separate model inputs from the prediction target."""

    if TARGET not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET}"
        )

    X = select_features(
        df,
        include_previous_gpa
    )

    y = pd.to_numeric(
        df[TARGET],
        errors="raise"
    ).copy()

    if y.isna().any():
        raise ValueError("Missing target values.")

    return X, y
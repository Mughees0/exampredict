import math

from ml.features import FEATURES, OPTIONAL_FEATURES


NUMERIC_RANGES = {
    "previous_gpa": (0, 4),
    "motivation_level": (1, 10),
    "study_hours_per_day": (0, 24),
    "exam_anxiety_score": (1, 10),
    "screen_time": (0, 24),
    "stress_level": (1, 10),
    "sleep_hours": (0, 24),
    "exercise_frequency": (0, 7),
    "time_management_score": (1, 10),
    "attendance_percentage": (0, 100),
}


CATEGORIES = {
    "study_environment": (
        "Cafe",
        "Co-Learning Group",
        "Dorm",
        "Library",
        "Quiet Room",
    ),

    "access_to_tutoring": (
        "Yes",
        "No",
    ),

    "major": (
        "Arts",
        "Biology",
        "Business",
        "Computer Science",
        "Engineering",
        "Psychology",
    ),

    "part_time_job": (
        "Yes",
        "No",
    ),
}


class InputValidationError(ValueError):

    def __init__(self, errors):

        self.errors = errors

        super().__init__("Invalid student input.")


def validate_student_input(data):
    """Validate and normalize incoming student attributes."""

    if not isinstance(data, dict):
        raise InputValidationError({
            "input": "Expected a JSON object."
        })

    validated = {}
    errors = {}

    for feature in FEATURES:

        value = data.get(feature)

        if value is None:

            if feature in OPTIONAL_FEATURES:
                validated[feature] = None
                continue

            errors[feature] = "This field is required."
            continue

        if feature in NUMERIC_RANGES:

            try:

                if isinstance(value, bool):
                    raise ValueError

                value = float(value)

            except (TypeError, ValueError, OverflowError):

                errors[feature] = (
                    "Must be a valid number."
                )

                continue

            minimum, maximum = NUMERIC_RANGES[feature]

            if (
                not math.isfinite(value)
                or not minimum <= value <= maximum
            ):

                errors[feature] = (
                    f"Must be between {minimum} "
                    f"and {maximum}."
                )

                continue

        elif feature in CATEGORIES:

            if not isinstance(value, str):

                errors[feature] = (
                    "Must be a valid category."
                )

                continue

            value = value.strip()

            if value not in CATEGORIES[feature]:

                errors[feature] = (
                    f"Allowed values: "
                    f"{', '.join(CATEGORIES[feature])}"
                )

                continue

        validated[feature] = value

    if errors:
        raise InputValidationError(errors)

    return validated
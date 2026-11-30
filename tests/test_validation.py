import unittest

from app.validation import (
    validate_student_input,
    InputValidationError,
)


def sample_student():

    return {
        "previous_gpa": 3.5,
        "motivation_level": 7,
        "study_hours_per_day": 4,
        "exam_anxiety_score": 6,
        "screen_time": 8,
        "stress_level": 5,
        "sleep_hours": 8,
        "exercise_frequency": 3,
        "time_management_score": 7,
        "attendance_percentage": 90,
        "study_environment": "Library",
        "access_to_tutoring": "Yes",
        "major": "Computer Science",
        "part_time_job": "No",
    }


class TestValidation(unittest.TestCase):

    def test_valid_input(self):

        result = validate_student_input(
            sample_student()
        )

        self.assertEqual(len(result), 14)

    def test_missing_required_feature(self):

        student = sample_student()

        del student["previous_gpa"]

        with self.assertRaises(InputValidationError):
            validate_student_input(student)

    def test_invalid_attendance(self):

        student = sample_student()

        student["attendance_percentage"] = 150

        with self.assertRaises(InputValidationError):
            validate_student_input(student)

    def test_invalid_category(self):

        student = sample_student()

        student["major"] = "Unknown"

        with self.assertRaises(InputValidationError):
            validate_student_input(student)

    def test_optional_feature(self):

        student = sample_student()

        del student["stress_level"]

        result = validate_student_input(student)

        self.assertIsNone(result["stress_level"])

    def test_nonfinite_number(self):

        student = sample_student()

        student["previous_gpa"] = float("nan")

        with self.assertRaises(InputValidationError):
            validate_student_input(student)

    def test_multiple_errors(self):

        student = sample_student()

        student["previous_gpa"] = 5
        student["sleep_hours"] = -3

        with self.assertRaises(InputValidationError) as ctx:
            validate_student_input(student)

        self.assertEqual(len(ctx.exception.errors), 2)
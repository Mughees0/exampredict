import unittest

from app.recommendations import (
    generate_recommendations,
)

from tests.test_validation import sample_student


class TestRecommendations(unittest.TestCase):

    def test_positive_habits(self):

        result = generate_recommendations(
            sample_student()
        )

        self.assertEqual(len(result), 1)

        self.assertIn("Maintain", result[0])

    def test_low_study_hours(self):

        student = sample_student()

        student["study_hours_per_day"] = 1

        result = generate_recommendations(student)

        self.assertTrue(
            any("study routine" in item for item in result)
        )

    def test_multiple_recommendations(self):

        student = sample_student()

        student["study_hours_per_day"] = 1
        student["attendance_percentage"] = 50
        student["sleep_hours"] = 5

        result = generate_recommendations(student)

        self.assertGreaterEqual(len(result), 3)

    def test_optional_stress(self):

        student = sample_student()

        student["stress_level"] = None

        result = generate_recommendations(student)

        self.assertIsInstance(result, list)
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from ml.analysis import (
    calculate_correlations,
    analyze_categories,
    generate_summary,
    generate_charts,
    save_report,
)


class TestAnalysis(unittest.TestCase):

    def setUp(self):

        self.df = pd.DataFrame({
            "student_id": [1, 2, 3, 4, 5],
            "study_hours_per_day": [2, 4, 6, 8, 10],
            "attendance_percentage": [50, 60, 70, 80, 90],
            "previous_gpa": [2, 2.5, 3, 3.5, 4],
            "exam_score": [60, 70, 80, 90, 100],
            "major": ["IT", "IT", "Arts", "Arts", "IT"],
            "dropout_risk": ["No"] * 5,
        })

    def test_positive_correlation(self):

        result = calculate_correlations(self.df)

        self.assertAlmostEqual(
            result["study_hours_per_day"],
            1.0
        )

    def test_excluded_columns(self):

        result = calculate_correlations(self.df)

        for column in [
            "student_id",
            "dropout_risk",
            "exam_score"
        ]:
            self.assertNotIn(column, result.index)

    def test_summary_statistics(self):

        report = generate_summary(self.df)

        self.assertEqual(report["records"], 5)

        self.assertEqual(
            report["exam_scores"]["mean"],
            80
        )

    def test_perfect_scores(self):

        report = generate_summary(self.df)

        self.assertEqual(
            report["exam_scores"]["perfect_scores"],
            1
        )

        self.assertEqual(
            report["exam_scores"]["perfect_score_percentage"],
            20
        )

    def test_categorical_analysis(self):

        result = analyze_categories(self.df)

        self.assertIn("major", result)
        self.assertEqual(len(result["major"]), 2)

    def test_generate_charts(self):

        with TemporaryDirectory() as directory:

            generate_charts(self.df, directory)

            files = list(
                Path(directory).glob("*.png")
            )

            self.assertEqual(len(files), 5)

    def test_save_report(self):

        with TemporaryDirectory() as directory:

            report = generate_summary(self.df)

            path = save_report(report, directory)

            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
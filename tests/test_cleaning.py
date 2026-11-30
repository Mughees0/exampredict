import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ml.cleaning import clean_dataset, save_dataset


class TestCleaning(unittest.TestCase):

    def setUp(self):

        self.df = pd.DataFrame({
            "student_id": [1, 2, 3],
            "study_hours_per_day": [2, 4, 6],
            "attendance_percentage": [70, 85, 95],
            "previous_gpa": [2.5, 3.2, 3.8],
            "sleep_hours": [6, 7, 8],
            "motivation_level": [4, 6, 9],
            "time_management_score": [5, 7, 9],
            "exam_score": [55, 75, 90],
        })

    def test_valid_dataset(self):
        cleaned, report = clean_dataset(self.df)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(report["final_rows"], 3)

    def test_duplicate_removal(self):
        df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True
        )

        cleaned, report = clean_dataset(df)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(report["duplicates_removed"], 1)

    def test_invalid_attendance(self):
        self.df.loc[0, "attendance_percentage"] = 150

        cleaned, report = clean_dataset(self.df)

        self.assertTrue(
            pd.isna(cleaned.loc[0, "attendance_percentage"])
        )

        self.assertEqual(
            report["invalid_values"]["attendance_percentage"],
            1
        )

    def test_invalid_study_hours(self):
        self.df.loc[0, "study_hours_per_day"] = -5

        cleaned, report = clean_dataset(self.df)

        self.assertTrue(
            pd.isna(cleaned.loc[0, "study_hours_per_day"])
        )

    def test_invalid_exam_score(self):
        self.df.loc[0, "exam_score"] = 150

        cleaned, report = clean_dataset(self.df)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(
            report["invalid_targets_removed"], 1
        )

    def test_missing_exam_score(self):
        self.df.loc[0, "exam_score"] = None

        cleaned, report = clean_dataset(self.df)

        self.assertEqual(len(cleaned), 2)

    def test_missing_predictor(self):
        self.df.loc[0, "sleep_hours"] = None

        cleaned, report = clean_dataset(self.df)

        self.assertEqual(len(cleaned), 3)
        self.assertTrue(
            pd.isna(cleaned.loc[0, "sleep_hours"])
        )

    def test_original_dataset_unchanged(self):
        original = self.df.copy(deep=True)

        clean_dataset(self.df)

        pd.testing.assert_frame_equal(
            self.df,
            original
        )

    def test_conflicting_student_ids(self):
        self.df.loc[1, "student_id"] = 1

        with self.assertRaises(ValueError):
            clean_dataset(self.df)

    def test_missing_columns(self):
        df = self.df.drop(columns=["sleep_hours"])

        with self.assertRaises(ValueError):
            clean_dataset(df)

    def test_no_valid_records(self):
        self.df["exam_score"] = -1

        with self.assertRaises(ValueError):
            clean_dataset(self.df)

    def test_save_dataset(self):
        with TemporaryDirectory() as directory:

            path = Path(directory) / "cleaned.csv"

            save_dataset(self.df, path)

            self.assertTrue(path.is_file())

            restored = pd.read_csv(path)

            pd.testing.assert_frame_equal(
                restored,
                self.df
            )


if __name__ == "__main__":
    unittest.main()
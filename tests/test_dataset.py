import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ml.dataset import load_dataset, inspect_dataset


class TestDataset(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.filepath = (
            Path(self.temp_dir.name) / "students.csv"
        )

        self.df = pd.DataFrame({
            "study_hours_per_day": [2, 4, 6],
            "attendance_percentage": [70, 85, 95],
            "exam_score": [55, 75, 90],
        })

        self.df.to_csv(self.filepath, index=False)

    def test_load_dataset(self):
        df = load_dataset(self.filepath)
        self.assertEqual(len(df), 3)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("nonexistent.csv")

    def test_empty_dataset(self):
        pd.DataFrame(
            columns=["exam_score"]
        ).to_csv(self.filepath, index=False)

        with self.assertRaises(ValueError):
            load_dataset(self.filepath)

    def test_missing_target(self):
        self.df.drop(
            columns=["exam_score"]
        ).to_csv(self.filepath, index=False)

        with self.assertRaises(ValueError):
            load_dataset(self.filepath)

    def test_row_count(self):
        report = inspect_dataset(self.df)
        self.assertEqual(report["rows"], 3)

    def test_column_count(self):
        report = inspect_dataset(self.df)
        self.assertEqual(report["columns"], 3)

    def test_missing_values(self):
        self.df.loc[0, "exam_score"] = None

        report = inspect_dataset(self.df)

        self.assertEqual(
            report["missing_values"]["exam_score"], 1
        )

    def test_duplicate_rows(self):
        df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True
        )

        report = inspect_dataset(df)

        self.assertEqual(report["duplicate_rows"], 1)

    def test_missing_expected_columns(self):
        report = inspect_dataset(self.df)

        self.assertIn(
            "previous_gpa",
            report["missing_expected_columns"]
        )


if __name__ == "__main__":
    unittest.main()
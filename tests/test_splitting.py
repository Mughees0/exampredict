import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from ml.splitting import split_dataset, save_splits


class TestSplitting(unittest.TestCase):

    def setUp(self):

        self.df = pd.DataFrame({
            "student_id": range(100),
            "exam_score": [80] * 100,
        })

    def test_split_sizes(self):

        train, validation, test = split_dataset(self.df)

        self.assertEqual(len(train), 70)
        self.assertEqual(len(validation), 15)
        self.assertEqual(len(test), 15)

    def test_no_data_loss(self):

        splits = split_dataset(self.df)

        self.assertEqual(
            sum(len(split) for split in splits),
            len(self.df)
        )

        combined = pd.concat(splits)

        self.assertEqual(
            set(combined["student_id"]),
            set(self.df["student_id"])
        )

    def test_no_overlap(self):

        train, validation, test = split_dataset(self.df)

        train_ids = set(train["student_id"])
        validation_ids = set(validation["student_id"])
        test_ids = set(test["student_id"])

        self.assertTrue(
            train_ids.isdisjoint(validation_ids)
        )

        self.assertTrue(
            train_ids.isdisjoint(test_ids)
        )

        self.assertTrue(
            validation_ids.isdisjoint(test_ids)
        )

    def test_reproducibility(self):

        first = split_dataset(self.df)
        second = split_dataset(self.df)

        for a, b in zip(first, second):
            pd.testing.assert_frame_equal(a, b)

    def test_small_dataset(self):

        with self.assertRaises(ValueError):
            split_dataset(self.df.head(5))

    def test_duplicate_ids(self):

        self.df.loc[1, "student_id"] = 0

        with self.assertRaises(ValueError):
            split_dataset(self.df)

    def test_save_splits(self):

        with TemporaryDirectory() as directory:

            save_splits(
                *split_dataset(self.df),
                directory
            )

            for name in [
                "train",
                "validation",
                "test"
            ]:
                path = Path(directory) / f"{name}.csv"

                self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
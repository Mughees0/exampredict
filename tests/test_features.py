import unittest

import pandas as pd

from ml.features import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    select_features,
    separate_features_target,
)


class TestFeatures(unittest.TestCase):

    def setUp(self):

        data = {
            feature: [1, 2, 3]
            for feature in NUMERIC_FEATURES
        }

        data.update({
            feature: ["A", "B", "A"]
            for feature in CATEGORICAL_FEATURES
        })

        data.update({
            "student_id": [100, 101, 102],
            "dropout_risk": ["No", "Yes", "No"],
            "exam_score": [60, 75, 90],
        })

        self.df = pd.DataFrame(data)

    def test_feature_selection(self):

        result = select_features(self.df)

        self.assertEqual(
            result.columns.tolist(),
            list(FEATURES)
        )

    def test_excluded_features(self):

        result = select_features(self.df)

        for column in [
            "student_id",
            "dropout_risk",
            "exam_score"
        ]:
            self.assertNotIn(
                column,
                result.columns
            )

    def test_missing_required_feature(self):

        df = self.df.drop(
            columns=["sleep_hours"]
        )

        with self.assertRaises(ValueError):
            select_features(df)

    def test_optional_feature(self):

        df = self.df.drop(
            columns=["stress_level"]
        )

        result = select_features(df)

        self.assertTrue(
            result["stress_level"].isna().all()
        )

    def test_target_separation(self):

        X, y = separate_features_target(self.df)

        self.assertEqual(X.shape, (3, 14))

        self.assertEqual(
            y.tolist(),
            [60, 75, 90]
        )

    def test_without_previous_gpa(self):

        X = select_features(
            self.df,
            include_previous_gpa=False
        )

        self.assertNotIn(
            "previous_gpa",
            X.columns
        )

        self.assertEqual(X.shape, (3, 13))


if __name__ == "__main__":
    unittest.main()
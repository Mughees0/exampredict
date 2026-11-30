import unittest

import numpy as np
import pandas as pd

from ml.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    select_features,
)

from ml.preprocessing import (
    build_numeric_pipeline,
    build_categorical_pipeline,
    build_preprocessor,
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):

        data = {
            feature: [1.0, 2.0, 3.0]
            for feature in NUMERIC_FEATURES
        }

        data.update({
            feature: ["A", "B", "A"]
            for feature in CATEGORICAL_FEATURES
        })

        self.df = pd.DataFrame(data)

    def test_numeric_imputation(self):

        df = pd.DataFrame({
            "value": [1.0, np.nan, 3.0]
        })

        pipeline = build_numeric_pipeline(
            scale=False
        )

        result = pipeline.fit_transform(df)

        np.testing.assert_array_equal(
            result.flatten(),
            [1.0, 2.0, 3.0]
        )

    def test_numeric_scaling(self):

        df = pd.DataFrame({
            "value": [1.0, 2.0, 3.0]
        })

        pipeline = build_numeric_pipeline(
            scale=True
        )

        result = pipeline.fit_transform(df)

        self.assertAlmostEqual(
            float(result.mean()),
            0.0
        )

        self.assertAlmostEqual(
            float(result.std()),
            1.0
        )

    def test_categorical_encoding(self):

        df = pd.DataFrame({
            "category": ["A", "B", "A"]
        })

        pipeline = build_categorical_pipeline()

        result = pipeline.fit_transform(df)

        self.assertEqual(
            result.shape,
            (3, 2)
        )

    def test_unknown_category(self):

        train = pd.DataFrame({
            "category": ["A", "B"]
        })

        new = pd.DataFrame({
            "category": ["C"]
        })

        pipeline = build_categorical_pipeline()

        pipeline.fit(train)

        result = pipeline.transform(new)

        np.testing.assert_array_equal(
            result,
            [[0, 0]]
        )

    def test_complete_preprocessor(self):

        preprocessor = build_preprocessor()

        result = preprocessor.fit_transform(
            self.df
        )

        self.assertEqual(
            result.shape,
            (3, 18)
        )

    def test_no_validation_leakage(self):

        train = pd.DataFrame({
            "value": [1.0, 2.0, 3.0]
        })

        validation = pd.DataFrame({
            "value": [100.0]
        })

        pipeline = build_numeric_pipeline()

        pipeline.fit(train)

        original_mean = (
            pipeline.named_steps["scaler"]
            .mean_.copy()
        )

        pipeline.transform(validation)

        np.testing.assert_array_equal(
            original_mean,
            pipeline.named_steps["scaler"].mean_
        )

    def test_without_previous_gpa(self):

        X = select_features(
            self.df,
            include_previous_gpa=False
        )

        preprocessor = build_preprocessor(
            include_previous_gpa=False
        )

        result = preprocessor.fit_transform(X)

        self.assertEqual(
            result.shape,
            (3, 17)
        )


if __name__ == "__main__":
    unittest.main()
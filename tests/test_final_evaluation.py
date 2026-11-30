import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor

from ml.final_evaluation import (
    MODEL_NAMES,
    load_models,
    evaluate_test_models,
    analyze_score_ranges,
    generate_prediction_chart,
    generate_comparison_charts,
    save_report,
)


class TestFinalEvaluation(unittest.TestCase):

    def setUp(self):

        self.X = pd.DataFrame({
            "previous_gpa": [2, 3, 4]
        })

        self.y = pd.Series(
            [50, 70, 90]
        )

        self.model = DummyRegressor(
            strategy="mean"
        )

        self.model.fit(self.X, self.y)

    def test_missing_model(self):

        with TemporaryDirectory() as directory:

            with self.assertRaises(FileNotFoundError):
                load_models(directory)

    def test_load_models(self):

        with TemporaryDirectory() as directory:

            for name in MODEL_NAMES:

                joblib.dump(
                    self.model,
                    Path(directory) / f"{name}.joblib"
                )

            models = load_models(directory)

            self.assertEqual(len(models), 6)

    def test_evaluate_models(self):

        models = {
            "dummy": self.model
        }

        metrics, predictions = evaluate_test_models(
            models,
            self.X,
            self.y,
        )

        self.assertIn("dummy", metrics)

        np.testing.assert_allclose(
            predictions["dummy"],
            [70, 70, 70],
        )

        self.assertAlmostEqual(
            metrics["dummy"]["mae"],
            40 / 3,
        )

    def test_score_ranges(self):

        result = analyze_score_ranges(
            [50, 70, 90],
            [55, 75, 95],
        )

        self.assertEqual(
            result["below_60"]["records"],
            1,
        )

        self.assertEqual(
            result["below_60"]["mae"],
            5,
        )

    def test_empty_score_range(self):

        result = analyze_score_ranges(
            [90, 95],
            [91, 94],
        )

        self.assertEqual(
            result["below_60"]["records"],
            0,
        )

        self.assertIsNone(
            result["below_60"]["mae"]
        )

    def test_prediction_chart(self):

        with TemporaryDirectory() as directory:

            path = generate_prediction_chart(
                self.y,
                [55, 75, 95],
                "linear_regression",
                directory,
            )

            self.assertTrue(path.is_file())

    def test_comparison_charts(self):

        metrics = {
            "linear_regression": {
                "mae": 3.0,
                "rmse": 4.0,
                "r2": 0.87,
            },
            "random_forest": {
                "mae": 3.1,
                "rmse": 3.9,
                "r2": 0.88,
            },
        }

        with TemporaryDirectory() as directory:

            generate_comparison_charts(
                metrics,
                directory,
            )

            files = list(
                Path(directory).glob("*.png")
            )

            self.assertEqual(len(files), 3)

    def test_save_report(self):

        with TemporaryDirectory() as directory:

            path = save_report(
                {"evaluation_split": "test"},
                directory,
            )

            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
import unittest
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from ml.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from ml.random_forest import (
    build_random_forest,
    tune_random_forest,
    extract_feature_importance,
    save_random_forest,
    save_forest_report,
)


class TestRandomForest(unittest.TestCase):

    def setUp(self):

        data = {
            feature: np.arange(1, 21, dtype=float)
            for feature in NUMERIC_FEATURES
        }

        data.update({
            feature: ["A", "B"] * 10
            for feature in CATEGORICAL_FEATURES
        })

        self.X = pd.DataFrame(data)

        self.y = pd.Series(
            np.linspace(40, 100, 20)
        )

        self.parameters = {
            "n_estimators": 5,
            "max_depth": 3,
            "min_samples_leaf": 1,
        }

        self.model = build_random_forest(
            parameters=self.parameters,
            n_jobs=1,
        )

    def test_model_creation(self):

        model = self.model.named_steps["model"]

        self.assertEqual(model.n_estimators, 5)
        self.assertEqual(model.max_depth, 3)

    def test_model_training(self):

        self.model.fit(self.X, self.y)

        predictions = self.model.predict(self.X)

        self.assertEqual(len(predictions), 20)

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_prediction_range(self):

        self.model.fit(self.X, self.y)

        predictions = self.model.predict(self.X)

        self.assertTrue(
            ((predictions >= 0)
             & (predictions <= 100)).all()
        )

    def test_feature_importance(self):

        self.model.fit(self.X, self.y)

        importance = extract_feature_importance(
            self.model
        )

        self.assertIn(
            "numeric__previous_gpa",
            importance,
        )

        self.assertAlmostEqual(
            sum(importance.values()),
            1.0,
        )

    def test_without_gpa(self):

        model = build_random_forest(
            parameters=self.parameters,
            include_previous_gpa=False,
            n_jobs=1,
        )

        model.fit(self.X, self.y)

        original = model.predict(self.X)

        modified = self.X.copy()

        modified["previous_gpa"] = 999

        updated = model.predict(modified)

        np.testing.assert_allclose(
            original,
            updated,
        )

    def test_hyperparameter_tuning(self):

        grid = [
            self.parameters,
            {
                **self.parameters,
                "max_depth": 5,
            },
        ]

        model, report = tune_random_forest(
            self.X.iloc[:15],
            self.y.iloc[:15],
            self.X.iloc[15:],
            self.y.iloc[15:],
            parameter_grid=grid,
            n_jobs=1,
        )

        self.assertIsNotNone(model)

        self.assertEqual(
            len(report["experiments"]),
            2,
        )

        expected_rmse = min(
            experiment["metrics"]["rmse"]
            for experiment in report["experiments"]
        )

        self.assertEqual(
            report["best_metrics"]["rmse"],
            expected_rmse,
        )

    def test_empty_parameter_grid(self):

        with self.assertRaises(ValueError):

            tune_random_forest(
                self.X,
                self.y,
                self.X,
                self.y,
                parameter_grid=[],
            )

    def test_model_persistence(self):

        self.model.fit(self.X, self.y)

        with TemporaryDirectory() as directory:

            path = save_random_forest(
                self.model,
                directory,
                "test_forest",
            )

            restored = joblib.load(path)

            np.testing.assert_allclose(
                restored.predict(self.X),
                self.model.predict(self.X),
            )

    def test_save_report(self):

        with TemporaryDirectory() as directory:

            path = save_forest_report(
                {"status": "complete"},
                directory,
            )

            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
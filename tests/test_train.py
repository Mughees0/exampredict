import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from ml.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from ml.train import (
    build_models,
    train_models,
    evaluate_models,
    extract_coefficients,
    save_models,
)


class TestTraining(unittest.TestCase):

    def setUp(self):

        data = {
            feature: [1.0, 2.0, 3.0, 4.0]
            for feature in NUMERIC_FEATURES
        }

        data.update({
            feature: ["A", "B", "A", "B"]
            for feature in CATEGORICAL_FEATURES
        })

        self.X = pd.DataFrame(data)

        self.y = pd.Series(
            [60, 70, 80, 90]
        )

    def test_model_creation(self):

        models = build_models()

        self.assertEqual(len(models), 4)

    def test_dummy_mean_prediction(self):

        models = train_models(self.X, self.y)

        predictions = models["dummy"].predict(
            self.X
        )

        np.testing.assert_allclose(
            predictions,
            [75, 75, 75, 75],
        )

    def test_linear_predictions(self):

        models = train_models(self.X, self.y)

        predictions = models[
            "linear_regression"
        ].predict(self.X)

        self.assertEqual(len(predictions), 4)

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_gpa_only_prediction(self):

        models = train_models(self.X, self.y)

        predictions = models[
            "gpa_only"
        ].predict(self.X)

        np.testing.assert_allclose(
            predictions,
            self.y,
            atol=1e-8,
        )

    def test_model_without_gpa(self):

        models = train_models(self.X, self.y)

        model = models["linear_without_gpa"]

        original = model.predict(self.X)

        modified = self.X.copy()

        modified["previous_gpa"] = 100

        predictions = model.predict(modified)

        np.testing.assert_allclose(
            original,
            predictions,
        )

    def test_evaluate_all_models(self):

        models = train_models(self.X, self.y)

        results = evaluate_models(
            models,
            self.X,
            self.y,
        )

        self.assertEqual(len(results), 4)

        self.assertIn(
            "mae",
            results["linear_regression"],
        )

    def test_extract_coefficients(self):

        models = train_models(self.X, self.y)

        coefficients = extract_coefficients(
            models["linear_regression"]
        )

        self.assertIn(
            "numeric__previous_gpa",
            coefficients,
        )

    def test_model_persistence(self):

        models = train_models(self.X, self.y)

        with TemporaryDirectory() as directory:

            save_models(models, directory)

            path = (
                Path(directory)
                / "linear_regression.joblib"
            )

            self.assertTrue(path.is_file())

            restored = joblib.load(path)

            np.testing.assert_allclose(
                restored.predict(self.X),
                models["linear_regression"].predict(
                    self.X
                ),
            )


if __name__ == "__main__":
    unittest.main()
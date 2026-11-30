import unittest
from unittest.mock import Mock
from tempfile import TemporaryDirectory

from app.prediction import PredictionEngine
from app.validation import InputValidationError

from tests.test_validation import sample_student


class TestPrediction(unittest.TestCase):

    def setUp(self):

        self.linear = Mock()

        self.linear.predict.return_value = [72.5]

        self.forest = Mock()

        self.forest.predict.return_value = [75.0]

        self.engine = PredictionEngine(
            models={
                "linear_regression": self.linear,
                "random_forest": self.forest,
            }
        )

    def test_linear_prediction(self):

        result = self.engine.predict(
            sample_student()
        )

        self.assertEqual(
            result["predicted_score"],
            72.5,
        )

    def test_random_forest_prediction(self):

        result = self.engine.predict(
            sample_student(),
            "random_forest",
        )

        self.assertEqual(
            result["predicted_score"],
            75.0,
        )

    def test_risk_classification(self):

        result = self.engine.predict(
            sample_student()
        )

        self.assertEqual(
            result["risk_level"],
            "Moderate",
        )

    def test_model_comparison(self):

        result = self.engine.compare(
            sample_student()
        )

        self.assertEqual(
            result["score_difference"],
            2.5,
        )

    def test_bounded_prediction(self):

        self.linear.predict.return_value = [110]

        result = self.engine.predict(
            sample_student()
        )

        self.assertEqual(
            result["predicted_score"],
            100,
        )

    def test_unsupported_model(self):

        with self.assertRaises(ValueError):

            self.engine.predict(
                sample_student(),
                "unknown_model",
            )

    def test_invalid_input(self):

        with self.assertRaises(InputValidationError):
            self.engine.predict({})

        self.linear.predict.assert_not_called()

    def test_missing_model_file(self):

        with TemporaryDirectory() as directory:

            engine = PredictionEngine(
                models_directory=directory
            )

            with self.assertRaises(FileNotFoundError):
                engine.load_model("linear_regression")

    def test_nonfinite_prediction(self):

        self.linear.predict.return_value = [
            float("nan")
        ]

        with self.assertRaises(RuntimeError):
            self.engine.predict(sample_student())
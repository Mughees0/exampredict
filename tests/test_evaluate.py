import unittest

from ml.evaluate import calculate_metrics


class TestEvaluation(unittest.TestCase):

    def test_perfect_predictions(self):

        result = calculate_metrics(
            [60, 80, 100],
            [60, 80, 100],
        )

        self.assertEqual(result["mae"], 0)
        self.assertEqual(result["rmse"], 0)
        self.assertEqual(result["r2"], 1)

    def test_known_prediction_error(self):

        result = calculate_metrics(
            [60, 80, 100],
            [55, 75, 95],
        )

        self.assertAlmostEqual(result["mae"], 5)
        self.assertAlmostEqual(result["rmse"], 5)

    def test_out_of_range_predictions(self):

        result = calculate_metrics(
            [0, 100, 80],
            [-5, 105, 80],
        )

        self.assertEqual(
            result["predictions_below_zero"],
            1,
        )

        self.assertEqual(
            result["predictions_above_hundred"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
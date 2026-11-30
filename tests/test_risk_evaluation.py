import unittest

from ml.risk_evaluation import evaluate_risk


class TestRiskEvaluation(unittest.TestCase):

    def test_perfect_classification(self):

        result = evaluate_risk(
            [40, 70, 90],
            [40, 70, 90],
        )

        self.assertEqual(
            result["high_risk"]["precision"], 1
        )

        self.assertEqual(
            result["high_risk"]["recall"], 1
        )

    def test_missed_high_risk(self):

        result = evaluate_risk(
            [40, 70, 90],
            [65, 70, 90],
        )

        self.assertEqual(
            result["high_risk"]["false_negatives"], 1
        )

        self.assertEqual(
            result["high_risk"]["recall"], 0
        )

    def test_confusion_matrix(self):

        result = evaluate_risk(
            [40, 70, 90],
            [70, 90, 40],
        )

        matrix = result["confusion_matrix"]

        self.assertEqual(matrix["High"]["Moderate"], 1)
        self.assertEqual(matrix["Moderate"]["Low"], 1)
        self.assertEqual(matrix["Low"]["High"], 1)

    def test_no_high_risk_students(self):

        result = evaluate_risk(
            [85, 90, 95],
            [85, 90, 95],
        )

        self.assertIsNone(
            result["high_risk"]["recall"]
        )

    def test_invalid_predictions(self):

        with self.assertRaises(ValueError):

            evaluate_risk(
                [50],
                [float("nan")],
            )
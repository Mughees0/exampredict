import unittest

from app.risk import (
    classify_risk,
    RiskThresholds,
)


class TestRisk(unittest.TestCase):

    def test_high_risk(self):
        self.assertEqual(classify_risk(45), "High")

    def test_moderate_risk(self):
        self.assertEqual(classify_risk(70), "Moderate")

    def test_low_risk(self):
        self.assertEqual(classify_risk(90), "Low")

    def test_boundaries(self):

        self.assertEqual(classify_risk(60), "Moderate")

        self.assertEqual(classify_risk(80), "Low")

    def test_custom_thresholds(self):

        thresholds = RiskThresholds(
            high=50,
            low=75,
        )

        self.assertEqual(
            classify_risk(55, thresholds),
            "Moderate",
        )

    def test_invalid_thresholds(self):

        with self.assertRaises(ValueError):
            RiskThresholds(high=80, low=60)

    def test_invalid_score(self):

        with self.assertRaises(ValueError):
            classify_risk(110)
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from app import create_app

from app.database import (
    save_prediction,
    save_comparison,
    get_history,
)


def sample_result(model="linear_regression"):

    return {
        "model": model,
        "predicted_score": 75,
        "risk_level": "Moderate",

        "risk_thresholds": {
            "high": 60,
            "low": 80,
        },
    }


class TestDatabase(unittest.TestCase):

    def setUp(self):

        self.directory = TemporaryDirectory()

        self.addCleanup(
            self.directory.cleanup
        )

        self.app = create_app({
            "TESTING": True,

            "DATABASE": (
                Path(self.directory.name)
                / "test.db"
            ),
        })

    def test_empty_history(self):

        with self.app.app_context():

            self.assertEqual(
                get_history(),
                [],
            )

    def test_save_prediction(self):

        with self.app.app_context():

            identifier = save_prediction(
                sample_result()
            )

            history = get_history()

            self.assertEqual(len(history), 1)

            self.assertEqual(
                history[0]["id"],
                identifier,
            )

    def test_comparison(self):

        with self.app.app_context():

            result = save_comparison({
                "linear_regression": sample_result(),

                "random_forest": sample_result(
                    "random_forest"
                ),
            })

            history = get_history()

            self.assertEqual(len(history), 2)

            for prediction in history:

                self.assertEqual(
                    prediction["comparison_id"],
                    result["comparison_id"],
                )

    def test_history_limit(self):

        with self.app.app_context():

            for _ in range(5):

                save_prediction(sample_result())

            self.assertEqual(
                len(get_history(limit=2)),
                2,
            )

    def test_persistence(self):

        with self.app.app_context():

            save_prediction(sample_result())

        with self.app.app_context():

            self.assertEqual(
                len(get_history()),
                1,
            )

    def test_comparison_rollback(self):

        import sqlite3

        invalid = sample_result("random_forest")

        invalid["predicted_score"] = 150

        with self.app.app_context():

            with self.assertRaises(
                sqlite3.IntegrityError
            ):

                save_comparison({
                    "linear_regression": sample_result(),
                    "random_forest": invalid,
                })

            self.assertEqual(
                get_history(),
                [],
            )
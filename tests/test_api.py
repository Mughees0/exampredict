import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pandas as pd

from app import create_app
from app.prediction import PredictionEngine

from tests.test_validation import sample_student


class TestAPI(unittest.TestCase):

    def setUp(self):

        self.directory = TemporaryDirectory()

        self.addCleanup(
            self.directory.cleanup
        )

        path = Path(self.directory.name)

        self.linear = Mock()

        self.linear.predict.return_value = [72.5]

        self.forest = Mock()

        self.forest.predict.return_value = [75.0]

        engine = PredictionEngine(
            models={
                "linear_regression": self.linear,
                "random_forest": self.forest,
            }
        )

        metrics_path = path / "metrics.json"

        metrics_path.write_text(
            json.dumps({
                "evaluation_split": "test",
                "test_records": 12000,
            })
        )

        analysis_path = path / "analysis.json"

        analysis_path.write_text(
            json.dumps({
                "records": 56000,
                "attributes": 31,
            })
        )

        train_path = path / "train.csv"

        student = sample_student()

        student["exam_score"] = 80

        pd.DataFrame([student]).to_csv(
            train_path,
            index=False,
        )

        self.app = create_app(

            config={
                "TESTING": True,
                "DATABASE": path / "test.db",
                "METRICS_PATH": metrics_path,
                "ANALYSIS_PATH": analysis_path,
                "TRAIN_DATA_PATH": train_path,
            },

            prediction_engine=engine,
        )

        self.client = self.app.test_client()

    def test_predict(self):

        response = self.client.post(
            "/api/predict",
            json={
                "student": sample_student(),
                "model": "linear_regression",
            },
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json["predicted_score"],
            72.5,
        )

        self.assertIn(
            "prediction_id",
            response.json,
        )

    def test_random_forest(self):

        response = self.client.post(
            "/api/predict",
            json={
                "student": sample_student(),
                "model": "random_forest",
            },
        )

        self.assertEqual(
            response.json["predicted_score"],
            75,
        )

    def test_compare(self):

        response = self.client.post(
            "/api/compare",
            json={
                "student": sample_student()
            },
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json["score_difference"],
            2.5,
        )

        history = self.client.get("/api/history")

        self.assertEqual(
            history.json["count"],
            2,
        )

    def test_invalid_input(self):

        response = self.client.post(
            "/api/predict",
            json={
                "student": {}
            },
        )

        self.assertEqual(
            response.status_code,
            400,
        )

        self.assertIn(
            "details",
            response.json,
        )

    def test_invalid_model(self):

        response = self.client.post(
            "/api/predict",
            json={
                "model": "unknown",
                "student": sample_student(),
            },
        )

        self.assertEqual(
            response.status_code,
            400,
        )

    def test_invalid_json(self):

        response = self.client.post(
            "/api/predict",
            data="invalid json",
            content_type="application/json",
        )

        self.assertEqual(
            response.status_code,
            400,
        )

    def test_missing_student(self):

        response = self.client.post(
            "/api/predict",
            json={},
        )

        self.assertEqual(
            response.status_code,
            400,
        )

    def test_history(self):

        self.client.post(
            "/api/predict",
            json={
                "student": sample_student()
            },
        )

        response = self.client.get(
            "/api/history"
        )

        self.assertEqual(
            response.json["count"],
            1,
        )

    def test_invalid_history_limit(self):

        response = self.client.get(
            "/api/history?limit=999"
        )

        self.assertEqual(
            response.status_code,
            400,
        )

    def test_metrics(self):

        response = self.client.get(
            "/api/metrics"
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json["test_records"],
            12000,
        )

    def test_dataset(self):

        response = self.client.get(
            "/api/dataset"
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json["summary"]["records"],
            56000,
        )

        self.assertEqual(
            len(response.json["preview"]),
            1,
        )

    def test_features(self):

        response = self.client.get(
            "/api/features"
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            len(response.json["features"]),
            14,
        )

    def test_missing_resource(self):

        self.app.config["METRICS_PATH"] = (
            Path(self.directory.name)
            / "missing.json"
        )

        response = self.client.get(
            "/api/metrics"
        )

        self.assertEqual(
            response.status_code,
            503,
        )

    def test_failed_prediction_not_saved(self):

        self.linear.predict.return_value = [
            float("nan")
        ]

        response = self.client.post(
            "/api/predict",
            json={
                "student": sample_student()
            },
        )

        self.assertEqual(
            response.status_code,
            500,
        )

        history = self.client.get(
            "/api/history"
        )

        self.assertEqual(
            history.json["count"],
            0,
        )
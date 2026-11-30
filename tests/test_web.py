import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from app import create_app


class TestWeb(unittest.TestCase):

    def setUp(self):

        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.path = Path(self.directory.name)

        self.app = create_app({
            "TESTING": True,
            "DATABASE": self.path / "test.db",
            "METRICS_PATH": self.path / "metrics.json",
            "ANALYSIS_PATH": self.path / "analysis.json",
        })

        self.client = self.app.test_client()

    def check_page(self, url, expected):

        response = self.client.get(url)

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/html",
            response.content_type,
        )

        self.assertIn(
            expected.encode(),
            response.data,
        )

    def test_home(self):

        self.check_page(
            "/",
            "Understand academic performance",
        )

    def test_prediction(self):

        self.check_page(
            "/prediction",
            "Student performance prediction",
        )

    def test_dashboard(self):

        self.check_page(
            "/dashboard",
            "Analytics dashboard",
        )

    def test_dataset(self):

        self.check_page(
            "/dataset",
            "Dataset intelligence",
        )

    def test_about(self):

        self.check_page(
            "/about",
            "About ExamPredict",
        )

    def test_allowed_chart(self):

        path = self.path / "exam_score.png"

        path.write_bytes(b"test chart content")

        response = self.client.get(
            "/charts/eda/exam_score.png"
        )

        self.assertEqual(response.status_code, 200)

        response.close()

    def test_forbidden_chart(self):

        response = self.client.get(
            "/charts/eda/analysis.json"
        )

        self.assertEqual(response.status_code, 404)

    def test_missing_chart(self):

        response = self.client.get(
            "/charts/eda/correlations.png"
        )

        self.assertEqual(response.status_code, 404)
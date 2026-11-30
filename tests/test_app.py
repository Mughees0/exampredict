import unittest

from app import create_app


class TestApplication(unittest.TestCase):

    def test_configurable_thresholds(self):

        app = create_app({
            "TESTING": True,
            "RISK_HIGH_THRESHOLD": 50,
            "RISK_LOW_THRESHOLD": 75,
        })

        client = app.test_client()

        response = client.get("/api/features")

        self.assertEqual(
            response.json["risk_thresholds"],
            {"high": 50, "low": 75},
        )

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_home(self):
        response = self.client.get("/api/info")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["application"],
            "ExamPredict"
        )

    def test_health(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["status"],
            "healthy"
        )


if __name__ == "__main__":
    unittest.main()
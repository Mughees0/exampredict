from pathlib import Path
from app.web import web

from flask import Flask

from app.database import init_app
from app.prediction import PredictionEngine
from app.risk import RiskThresholds
from app.routes import api


BASE_DIR = Path(__file__).resolve().parent.parent


def create_app(config=None, prediction_engine=None):

    app = Flask(__name__)

    app.config.from_mapping({

        "DATABASE": (
            BASE_DIR / "instance" / "exampredict.db"
        ),

        "MODELS_DIRECTORY": (
            BASE_DIR / "models"
        ),

        "METRICS_PATH": (
            BASE_DIR
            / "reports"
            / "evaluation"
            / "metrics.json"
        ),

        "ANALYSIS_PATH": (
            BASE_DIR
            / "reports"
            / "eda"
            / "analysis.json"
        ),

        "TRAIN_DATA_PATH": (
            BASE_DIR
            / "data"
            / "processed"
            / "splits"
            / "train.csv"
        ),

        "RISK_HIGH_THRESHOLD": 60,

        "RISK_LOW_THRESHOLD": 80,

        "MAX_CONTENT_LENGTH": 16 * 1024,
    })

    app.config.from_prefixed_env(
        prefix="EXAMPREDICT"
    )

    if config is not None:
        app.config.update(config)

    if prediction_engine is None:

        prediction_engine = PredictionEngine(

            models_directory=app.config[
                "MODELS_DIRECTORY"
            ],

            thresholds=RiskThresholds(

                high=app.config[
                    "RISK_HIGH_THRESHOLD"
                ],

                low=app.config[
                    "RISK_LOW_THRESHOLD"
                ],
            ),
        )

    app.extensions["prediction_engine"] = (
        prediction_engine
    )

    init_app(app)

    app.register_blueprint(api)

    app.register_blueprint(web)

    @app.get("/api/info")
    def home():

        return {
            "application": "ExamPredict",
            "version": "1.0.0",
            "status": "running",
        }

    @app.get("/api/health")
    def health():

        return {
            "status": "healthy"
        }

    return app
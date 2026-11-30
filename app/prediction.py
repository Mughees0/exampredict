from pathlib import Path
import math

import joblib
import pandas as pd

from ml.features import select_features

from app.validation import validate_student_input
from app.risk import classify_risk, DEFAULT_THRESHOLDS
from app.recommendations import generate_recommendations


SUPPORTED_MODELS = (
    "linear_regression",
    "random_forest",
)


class PredictionEngine:

    def __init__(
        self,
        models_directory="models",
        thresholds=DEFAULT_THRESHOLDS,
        models=None,
    ):

        self.models_directory = Path(models_directory)

        self.thresholds = thresholds

        self.models = (
            dict(models)
            if models is not None
            else {}
        )

    def load_model(self, name):
        """Load a trained model and cache it."""

        if name not in SUPPORTED_MODELS:

            raise ValueError(
                f"Unsupported model: {name}"
            )

        if name not in self.models:

            path = (
                self.models_directory
                / f"{name}.joblib"
            )

            if not path.is_file():

                raise FileNotFoundError(
                    f"Trained model not found: {path}"
                )

            self.models[name] = joblib.load(path)

        return self.models[name]

    def _predict_validated(self, student, model_name):

        model = self.load_model(model_name)

        frame = pd.DataFrame([student])

        features = select_features(frame)

        raw_score = float(
            model.predict(features)[0]
        )

        if not math.isfinite(raw_score):

            raise RuntimeError(
                "Model returned an invalid prediction."
            )

        score = round(
            max(0.0, min(100.0, raw_score)),
            2,
        )

        return {
            "model": model_name,

            "predicted_score": score,

            "risk_level": classify_risk(
                score,
                self.thresholds,
            ),

            "risk_thresholds": {
                "high": self.thresholds.high,
                "low": self.thresholds.low,
            },

            "recommendations": (
                generate_recommendations(student)
            ),

            "experimental": True,

            "disclaimer": (
                "Educational estimate based on synthetic "
                "data. Model accuracy may depend on "
                "potential GPA-related target leakage. "
                "Not a verified academic risk assessment."
            ),
        }

    def predict(
        self,
        data,
        model_name="linear_regression",
    ):
        """Generate an individual student prediction."""

        student = validate_student_input(data)

        return self._predict_validated(
            student,
            model_name,
        )

    def compare(self, data):
        """Compare both models using identical student input."""

        student = validate_student_input(data)

        linear = self._predict_validated(
            student,
            "linear_regression",
        )

        forest = self._predict_validated(
            student,
            "random_forest",
        )

        difference = abs(
            linear["predicted_score"]
            - forest["predicted_score"]
        )

        return {
            "linear_regression": linear,

            "random_forest": forest,

            "score_difference": round(
                difference,
                2,
            ),
        }
import json

from pathlib import Path

import pandas as pd

from flask import (
    Blueprint,
    current_app,
    jsonify,
    request,
)

from app.prediction import SUPPORTED_MODELS

from app.validation import (
    InputValidationError,
    NUMERIC_RANGES,
    CATEGORIES,
)

from app.database import (
    save_prediction,
    save_comparison,
    get_history,
)

from ml.features import FEATURES, OPTIONAL_FEATURES


api = Blueprint(
    "api",
    __name__,
    url_prefix="/api",
)


def get_engine():

    return current_app.extensions[
        "prediction_engine"
    ]


def read_json_file(filepath):

    path = Path(filepath)

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_request():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        raise InputValidationError({
            "request": "Expected a JSON object."
        })

    return data


@api.errorhandler(InputValidationError)
def handle_validation_error(error):

    return jsonify({
        "error": "Validation failed.",
        "details": error.errors,
    }), 400


@api.errorhandler(FileNotFoundError)
def handle_missing_resource(error):

    current_app.logger.warning(str(error))

    return jsonify({
        "error": "A required application resource "
                 "is unavailable."
    }), 503


@api.errorhandler(RuntimeError)
def handle_runtime_error(error):

    current_app.logger.error(str(error))

    return jsonify({
        "error": "Prediction could not be completed."
    }), 500


@api.post("/predict")
def predict():

    data = read_request()

    model = data.get(
        "model",
        "linear_regression",
    )

    if model not in SUPPORTED_MODELS:

        raise InputValidationError({
            "model": "Unsupported prediction model."
        })

    student = data.get("student")

    result = get_engine().predict(
        student,
        model,
    )

    prediction_id = save_prediction(result)

    result["prediction_id"] = prediction_id

    return jsonify(result), 200


@api.post("/compare")
def compare():

    data = read_request()

    student = data.get("student")

    result = get_engine().compare(student)

    identifiers = save_comparison(result)

    result.update(identifiers)

    return jsonify(result), 200


@api.get("/history")
def history():

    try:

        limit = int(
            request.args.get("limit", 50)
        )

        predictions = get_history(limit)

    except ValueError:

        raise InputValidationError({
            "limit": "Must be an integer "
                     "between 1 and 100."
        })

    return jsonify({
        "count": len(predictions),
        "predictions": predictions,
    })


@api.get("/metrics")
def metrics():

    report = read_json_file(
        current_app.config["METRICS_PATH"]
    )

    return jsonify(report)


@api.get("/dataset")
def dataset():

    report = read_json_file(
        current_app.config["ANALYSIS_PATH"]
    )

    preview_columns = [
        "study_hours_per_day",
        "attendance_percentage",
        "previous_gpa",
        "sleep_hours",
        "motivation_level",
        "exam_score",
    ]

    preview = pd.read_csv(
        current_app.config["TRAIN_DATA_PATH"],
        usecols=preview_columns,
        nrows=5,
    )

    attribute_names = pd.read_csv(
    current_app.config["TRAIN_DATA_PATH"],
    nrows=0,
    ).columns.tolist()

    return jsonify({
        "synthetic": True,
        "source_split": "training",

        "summary": report,

        "preview": json.loads(
            preview.to_json(orient="records")
        ),
        "attribute_names": attribute_names
    })


@api.get("/features")
def features():

    schema = []

    for name in FEATURES:

        field = {
            "name": name,

            "required": (
                name not in OPTIONAL_FEATURES
            ),
        }

        if name in NUMERIC_RANGES:

            minimum, maximum = NUMERIC_RANGES[name]

            field.update({
                "type": "number",
                "minimum": minimum,
                "maximum": maximum,
            })

        elif name in CATEGORIES:

            field.update({
                "type": "category",
                "options": list(CATEGORIES[name]),
            })

        schema.append(field)

    thresholds = get_engine().thresholds

    return jsonify({
        "features": schema,
        "models": list(SUPPORTED_MODELS),

        "risk_thresholds": {
            "high": thresholds.high,
            "low": thresholds.low,
        },
    })
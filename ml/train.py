import json
from pathlib import Path

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml.dataset import load_dataset
from ml.features import separate_features_target

from ml.preprocessing import (
    build_preprocessor,
    build_numeric_pipeline,
)

from ml.evaluate import calculate_metrics


def build_linear_model(include_previous_gpa=True):
    """Build a complete Linear Regression pipeline."""

    preprocessor = build_preprocessor(
        scale=True,
        include_previous_gpa=include_previous_gpa,
    )

    preprocessor.set_params(
        categorical__encoder__drop="first"
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])


def build_gpa_model():
    """Build a diagnostic GPA-only regression model."""

    preprocessor = ColumnTransformer([
        (
            "numeric",
            build_numeric_pipeline(scale=True),
            ["previous_gpa"],
        ),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])


def build_models():
    """Construct the initial regression experiments."""

    return {
        "dummy": DummyRegressor(
            strategy="mean"
        ),

        "gpa_only": build_gpa_model(),

        "linear_regression": build_linear_model(),

        "linear_without_gpa": build_linear_model(
            include_previous_gpa=False
        ),
    }


def train_models(X_train, y_train):
    """Fit each model using training records only."""

    models = build_models()

    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_train, y_train)

    return models


def evaluate_models(models, X_val, y_val):
    """Evaluate trained models on validation records."""

    results = {}

    for name, model in models.items():

        predictions = model.predict(X_val)

        results[name] = calculate_metrics(
            y_val,
            predictions,
        )

    return results


def extract_coefficients(pipeline):
    """Extract feature names and regression coefficients."""

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()

    coefficients = {
        str(name): float(coefficient)
        for name, coefficient in zip(
            names,
            model.coef_,
            strict=True,
        )
    }

    return dict(
        sorted(
            coefficients.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
    )


def save_models(models, directory):
    """Persist complete fitted model pipelines."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, model in models.items():

        path = directory / f"{name}.joblib"

        joblib.dump(model, path)


def save_training_report(report, directory):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "linear_validation.json"

    with path.open("w") as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    return path


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Train regression models."
    )

    parser.add_argument("train")
    parser.add_argument("validation")

    parser.add_argument(
        "--models",
        default="models",
    )

    parser.add_argument(
        "--reports",
        default="reports/training",
    )

    args = parser.parse_args()

    train = load_dataset(args.train)

    validation = load_dataset(args.validation)

    X_train, y_train = separate_features_target(
        train
    )

    X_val, y_val = separate_features_target(
        validation
    )

    models = train_models(X_train, y_train)

    metrics = evaluate_models(
        models,
        X_val,
        y_val,
    )

    report = {
        "evaluation_split": "validation",

        "training_records": len(X_train),

        "validation_records": len(X_val),

        "metrics": metrics,

        "linear_coefficients": extract_coefficients(
            models["linear_regression"]
        ),
    }

    save_models(models, args.models)

    path = save_training_report(
        report,
        args.reports,
    )

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {path}")
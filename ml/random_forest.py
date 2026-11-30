import json
from pathlib import Path

import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ml.dataset import load_dataset
from ml.features import separate_features_target
from ml.preprocessing import build_preprocessor
from ml.evaluate import calculate_metrics


RANDOM_STATE = 42

PARAMETER_GRID = (
    {
        "n_estimators": 50,
        "max_depth": 10,
        "min_samples_leaf": 5,
    },
    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 5,
    },
    {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 5,
    },
    {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 1,
    },
)


def build_random_forest(
    parameters=None,
    include_previous_gpa=True,
    n_jobs=-1,
):
    """Build a complete Random Forest pipeline."""

    if parameters is None:
        parameters = PARAMETER_GRID[0]

    preprocessor = build_preprocessor(
        scale=False,
        include_previous_gpa=include_previous_gpa,
    )

    model = RandomForestRegressor(
        **parameters,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def tune_random_forest(
    X_train,
    y_train,
    X_val,
    y_val,
    include_previous_gpa=True,
    parameter_grid=None,
    n_jobs=-1,
):
    """Select the configuration with lowest validation RMSE."""

    if parameter_grid is None:
        parameter_grid = PARAMETER_GRID

    if not parameter_grid:
        raise ValueError("Parameter grid cannot be empty.")

    best_model = None
    best_rmse = float("inf")
    best_parameters = None
    best_metrics = None

    experiments = []

    for index, parameters in enumerate(
        parameter_grid,
        start=1,
    ):

        print(
            f"Experiment {index}/{len(parameter_grid)}: "
            f"{parameters}",
            flush=True,
        )

        model = build_random_forest(
            parameters=parameters,
            include_previous_gpa=include_previous_gpa,
            n_jobs=n_jobs,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        experiments.append({
            "parameters": parameters,
            "metrics": metrics,
        })

        print(
            f"RMSE: {metrics['rmse']:.4f}",
            flush=True,
        )

        if metrics["rmse"] < best_rmse:

            best_rmse = metrics["rmse"]
            best_model = model
            best_parameters = parameters
            best_metrics = metrics

    report = {
        "include_previous_gpa": include_previous_gpa,
        "best_parameters": best_parameters,
        "best_metrics": best_metrics,
        "experiments": experiments,
    }

    return best_model, report


def extract_feature_importance(pipeline):
    """Return transformed feature importance rankings."""

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()

    importance = {
        str(name): float(value)
        for name, value in zip(
            names,
            model.feature_importances_,
            strict=True,
        )
    }

    return dict(
        sorted(
            importance.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    )


def save_random_forest(model, directory, name):
    """Save a fitted Random Forest pipeline."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / f"{name}.joblib"

    joblib.dump(model, path, compress=3)

    return path


def save_forest_report(report, directory):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "forest_validation.json"

    with path.open("w") as file:

        json.dump(report, file, indent=4)

    return path

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Train and tune Random Forest models."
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

    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
    )

    args = parser.parse_args()

    train = load_dataset(args.train)

    validation = load_dataset(args.validation)

    X_train, y_train = separate_features_target(train)

    X_val, y_val = separate_features_target(validation)

    report = {
        "evaluation_split": "validation",
        "training_records": len(X_train),
        "validation_records": len(X_val),
        "models": {},
    }

    configurations = {
        "random_forest": True,
        "random_forest_without_gpa": False,
    }

    for name, include_gpa in configurations.items():

        print(f"\nTraining {name}...", flush=True)

        model, results = tune_random_forest(
            X_train,
            y_train,
            X_val,
            y_val,
            include_previous_gpa=include_gpa,
            n_jobs=args.jobs,
        )

        results["feature_importance"] = (
            extract_feature_importance(model)
        )

        report["models"][name] = results

        path = save_random_forest(
            model,
            args.models,
            name,
        )

        print(f"Model saved to: {path}")

    path = save_forest_report(
        report,
        args.reports,
    )

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {path}")
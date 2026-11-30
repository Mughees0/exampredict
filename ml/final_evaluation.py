import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ml.dataset import load_dataset
from ml.features import separate_features_target
from ml.evaluate import calculate_metrics


MODEL_NAMES = (
    "dummy",
    "gpa_only",
    "linear_regression",
    "linear_without_gpa",
    "random_forest",
    "random_forest_without_gpa",
)

MODEL_LABELS = {
    "dummy": "Dummy Regressor",
    "gpa_only": "GPA-only Regression",
    "linear_regression": "Linear Regression",
    "linear_without_gpa": "Linear without GPA",
    "random_forest": "Random Forest",
    "random_forest_without_gpa": "Forest without GPA",
}


def load_models(directory):
    """Load previously trained model pipelines."""

    directory = Path(directory)

    models = {}

    for name in MODEL_NAMES:

        path = directory / f"{name}.joblib"

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing trained model: {path}"
            )

        models[name] = joblib.load(path)

    return models


def evaluate_test_models(models, X_test, y_test):
    """Evaluate frozen models without further training."""

    metrics = {}
    predictions = {}

    for name, model in models.items():

        print(f"Evaluating {name}...")

        predicted = model.predict(X_test)

        predictions[name] = predicted

        metrics[name] = calculate_metrics(
            y_test,
            predicted,
        )

    return metrics, predictions


def analyze_score_ranges(y_true, y_pred):
    """Evaluate prediction errors across actual score ranges."""

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    ranges = {
        "below_60": actual < 60,

        "60_to_79": (
            (actual >= 60) & (actual < 80)
        ),

        "80_to_100": actual >= 80,
    }

    results = {}

    for name, mask in ranges.items():

        count = int(mask.sum())

        mae = None

        if count:
            mae = float(
                np.abs(
                    actual[mask] - predicted[mask]
                ).mean()
            )

        results[name] = {
            "records": count,
            "mae": mae,
        }

    return results


def generate_prediction_chart(
    y_true,
    y_pred,
    name,
    directory,
):
    """Plot actual examination scores against predictions."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    lower = min(0, actual.min(), predicted.min())
    upper = max(100, actual.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        actual,
        predicted,
        alpha=0.15,
        s=10,
        color="#2563eb",
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="#dc2626",
        label="Perfect prediction",
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_title(
        f"{MODEL_LABELS.get(name, name)}: "
        "Actual vs Predicted"
    )

    ax.set_xlabel("Actual exam score")
    ax.set_ylabel("Predicted exam score")

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    path = directory / f"{name}_predictions.png"

    fig.savefig(path, dpi=150)

    plt.close(fig)

    return path


def generate_comparison_charts(metrics, directory):
    """Generate comparative MAE, RMSE and R² charts."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    names = list(metrics)

    labels = [
        MODEL_LABELS.get(name, name)
        for name in names
    ]

    for metric in ("mae", "rmse", "r2"):

        values = [
            metrics[name][metric]
            for name in names
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.barh(
            labels,
            values,
            color="#2563eb",
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
        )

        ax.margins(x=0.15)

        ax.set_title(
            f"Test-set model comparison: {metric.upper()}"
        )

        ax.set_xlabel(metric.upper())

        ax.invert_yaxis()

        fig.tight_layout()

        fig.savefig(
            directory / f"comparison_{metric}.png",
            dpi=150,
        )

        plt.close(fig)


def save_report(report, directory):
    """Save final model evaluation results."""

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "metrics.json"

    with path.open("w") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    return path

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate trained models on test data."
    )

    parser.add_argument("test")

    parser.add_argument(
        "--models",
        default="models",
    )

    parser.add_argument(
        "--reports",
        default="reports/evaluation",
    )

    args = parser.parse_args()

    test = load_dataset(args.test)

    X_test, y_test = separate_features_target(test)

    models = load_models(args.models)

    metrics, predictions = evaluate_test_models(
        models,
        X_test,
        y_test,
    )

    score_ranges = {}

    bounded_metrics = {}

    for name, predicted in predictions.items():

        score_ranges[name] = analyze_score_ranges(
            y_test,
            predicted,
        )

        bounded_metrics[name] = calculate_metrics(
            y_test,
            np.clip(predicted, 0, 100),
        )

        generate_prediction_chart(
            y_test,
            predicted,
            name,
            args.reports,
        )

    generate_comparison_charts(
        metrics,
        args.reports,
    )

    report = {
        "evaluation_split": "test",

        "test_records": len(X_test),

        "metrics": metrics,

        "bounded_metrics": bounded_metrics,

        "score_range_analysis": score_ranges,

        "limitations": [
            "The dataset contains synthetic student records.",
            "Previous GPA may contain target leakage.",
            "Academic risk is not a verified dropout outcome.",
            "Predictions are educational estimates.",
        ],
    }

    path = save_report(
        report,
        args.reports,
    )

    print(json.dumps(report, indent=4))

    print(f"\nFinal evaluation saved to: {path}")
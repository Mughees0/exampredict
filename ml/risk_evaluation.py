import json
from pathlib import Path

import joblib
import numpy as np

from ml.dataset import load_dataset
from ml.features import separate_features_target
from app.risk import classify_risk, DEFAULT_THRESHOLDS


MODELS = (
    "linear_regression",
    "random_forest",
)

LABELS = ("High", "Moderate", "Low")


def safe_divide(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def binary_metrics(actual, predicted):

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fn = int((actual & ~predicted).sum())

    return {
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,

        "precision": safe_divide(tp, tp + fp),

        "recall": safe_divide(tp, tp + fn),

        "false_negative_rate": safe_divide(
            fn, fn + tp
        ),

        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "accuracy": safe_divide(
            tp + tn,
            tp + tn + fp + fn
        ),
    }


def evaluate_risk(
    y_true,
    y_pred,
    thresholds=DEFAULT_THRESHOLDS,
):

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or actual.shape != predicted.shape
        or actual.size == 0
    ):
        raise ValueError("Invalid prediction dimensions.")

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("Scores must be finite.")

    if ((actual < 0) | (actual > 100)).any():
        raise ValueError("Invalid actual scores.")

    # Match the behavior of our application prediction engine.
    predicted = np.asarray([
        round(float(score), 2)
        for score in np.clip(predicted, 0, 100)
    ])

    actual_labels = np.array([
        classify_risk(score, thresholds)
        for score in actual
    ])

    predicted_labels = np.array([
        classify_risk(score, thresholds)
        for score in predicted
    ])

    matrix = {}

    for actual_label in LABELS:

        matrix[actual_label] = {}

        for predicted_label in LABELS:

            matrix[actual_label][predicted_label] = int(
                (
                    (actual_labels == actual_label)
                    & (predicted_labels == predicted_label)
                ).sum()
            )

    return {
        "records": len(actual),

        "thresholds": {
            "high": thresholds.high,
            "low": thresholds.low,
        },

        "high_risk": binary_metrics(
            actual < thresholds.high,
            predicted < thresholds.high,
        ),

        "high_or_moderate_risk": binary_metrics(
            actual < thresholds.low,
            predicted < thresholds.low,
        ),

        "confusion_matrix": matrix,
    }


def main():

    test = load_dataset(
        "data/processed/splits/test.csv"
    )

    X_test, y_test = separate_features_target(test)

    report = {
        "evaluation_split": "test",
        "test_records": len(test),
        "models": {},
        "experimental": True,
    }

    for name in MODELS:

        model = joblib.load(
            Path("models") / f"{name}.joblib"
        )

        predictions = model.predict(X_test)

        report["models"][name] = evaluate_risk(
            y_test,
            predictions,
        )

    path = Path(
        "reports/evaluation/risk_metrics.json"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
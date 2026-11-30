import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def calculate_metrics(y_true, y_pred):
    """Calculate regression performance metrics."""

    predictions = np.asarray(y_pred)

    return {
        "mae": float(
            mean_absolute_error(y_true, predictions)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, predictions)
            )
        ),

        "r2": float(
            r2_score(y_true, predictions)
        ),

        "predictions_below_zero": int(
            (predictions < 0).sum()
        ),

        "predictions_above_hundred": int(
            (predictions > 100).sum()
        ),
    }
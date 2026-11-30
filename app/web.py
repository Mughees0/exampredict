from pathlib import Path

from flask import (
    Blueprint,
    render_template,
    current_app,
    send_from_directory,
    abort,
)


web = Blueprint("web", __name__)


@web.get("/")
def home():
    return render_template("home.html")


@web.get("/prediction")
def prediction():
    return render_template("prediction.html")


@web.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@web.get("/dataset")
def dataset():
    return render_template("dataset.html")


@web.get("/about")
def about():
    return render_template("about.html")


@web.get("/charts/<group>/<filename>")
def charts(group, filename):

    allowed = {
        "eda": {
            "exam_score.png",
            "study_hours_per_day.png",
            "attendance_percentage.png",
            "previous_gpa.png",
            "correlations.png",
        },

        "evaluation": {
            "linear_regression_predictions.png",
            "random_forest_predictions.png",
            "comparison_mae.png",
            "comparison_rmse.png",
            "comparison_r2.png",
        },
    }

    if filename not in allowed.get(group, set()):
        abort(404)

    config_key = (
        "ANALYSIS_PATH"
        if group == "eda"
        else "METRICS_PATH"
    )

    directory = Path(
        current_app.config[config_key]
    ).parent

    return send_from_directory(
        directory,
        filename,
    )
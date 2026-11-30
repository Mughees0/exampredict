import sqlite3

from pathlib import Path
from uuid import uuid4

from flask import current_app, g


SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    model TEXT NOT NULL,

    predicted_score REAL NOT NULL
        CHECK (predicted_score BETWEEN 0 AND 100),

    risk_level TEXT NOT NULL
        CHECK (risk_level IN ('High', 'Moderate', 'Low')),

    high_threshold REAL NOT NULL,

    low_threshold REAL NOT NULL,

    comparison_id TEXT,

    created_at TEXT NOT NULL DEFAULT (
        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    )
);
"""


def get_db():
    """Create or retrieve the current database connection."""

    if "db" not in g:

        path = Path(current_app.config["DATABASE"])

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        g.db = sqlite3.connect(path)

        g.db.row_factory = sqlite3.Row

        g.db.executescript(SCHEMA)

    return g.db


def close_db(error=None):
    """Close the database connection."""

    db = g.pop("db", None)

    if db is not None:
        db.close()


def init_app(app):
    """Register database lifecycle management."""

    app.teardown_appcontext(close_db)


def insert_prediction(db, result, comparison_id=None):
    """Insert a prediction into the database."""

    cursor = db.execute(
        """
        INSERT INTO predictions (
            model,
            predicted_score,
            risk_level,
            high_threshold,
            low_threshold,
            comparison_id
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            result["model"],
            result["predicted_score"],
            result["risk_level"],
            result["risk_thresholds"]["high"],
            result["risk_thresholds"]["low"],
            comparison_id,
        ),
    )

    return cursor.lastrowid


def save_prediction(result):
    """Persist an individual prediction."""

    db = get_db()

    with db:
        prediction_id = insert_prediction(
            db,
            result,
        )

    return prediction_id


def save_comparison(comparison):
    """Persist both model predictions in one transaction."""

    db = get_db()

    comparison_id = str(uuid4())

    with db:

        linear_id = insert_prediction(
            db,
            comparison["linear_regression"],
            comparison_id,
        )

        forest_id = insert_prediction(
            db,
            comparison["random_forest"],
            comparison_id,
        )

    return {
        "comparison_id": comparison_id,
        "linear_prediction_id": linear_id,
        "forest_prediction_id": forest_id,
    }


def get_history(limit=50):
    """Retrieve the most recent predictions."""

    if not 1 <= limit <= 100:
        raise ValueError(
            "Limit must be between 1 and 100."
        )

    db = get_db()

    rows = db.execute(
        """
        SELECT *
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    return [dict(row) for row in rows]
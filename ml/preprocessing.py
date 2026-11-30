from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from ml.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    get_feature_names,
)


def build_numeric_pipeline(scale=True):
    """Create preprocessing steps for numerical features."""

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            )
        )
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    return Pipeline(steps)


def build_categorical_pipeline():
    """Create preprocessing steps for categorical features."""

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True,
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        ),
    ])


def build_preprocessor(
    scale=True,
    include_previous_gpa=True
):
    """Combine numerical and categorical preprocessing."""

    selected = get_feature_names(
        include_previous_gpa
    )

    numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if feature in selected
    ]

    categorical = [
        feature
        for feature in CATEGORICAL_FEATURES
        if feature in selected
    ]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                build_numeric_pipeline(scale),
                numeric,
            ),
            (
                "categorical",
                build_categorical_pipeline(),
                categorical,
            ),
        ],
        remainder="drop",
    )
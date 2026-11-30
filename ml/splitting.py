from pathlib import Path

from sklearn.model_selection import train_test_split

from ml.dataset import load_dataset
from ml.cleaning import save_dataset


RANDOM_STATE = 42


def split_dataset(df, random_state=RANDOM_STATE):
    """Split records into training, validation and test sets."""

    if len(df) < 10:
        raise ValueError(
            "Dataset must contain at least 10 records."
        )

    if "student_id" not in df.columns:
        raise ValueError("Missing student identifiers.")

    if df["student_id"].isna().any():
        raise ValueError("Missing student identifiers.")

    if df["student_id"].duplicated().any():
        raise ValueError("Student identifiers must be unique.")

    train, remaining = train_test_split(
        df,
        test_size=0.30,
        random_state=random_state,
        shuffle=True,
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=random_state,
        shuffle=True,
    )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def save_splits(train, validation, test, directory):

    directory = Path(directory)

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    return {
        name: save_dataset(
            dataset,
            directory / f"{name}.csv"
        )
        for name, dataset in datasets.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Split student dataset."
    )

    parser.add_argument("input")
    parser.add_argument("output")

    args = parser.parse_args()

    dataset = load_dataset(args.input)

    train, validation, test = split_dataset(dataset)

    save_splits(
        train,
        validation,
        test,
        args.output
    )

    print(f"Total records: {len(dataset)}")
    print(f"Training records: {len(train)}")
    print(f"Validation records: {len(validation)}")
    print(f"Testing records: {len(test)}")
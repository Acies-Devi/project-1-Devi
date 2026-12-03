from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
SEED = 42


def load_data(filename: str) -> pd.DataFrame:
    """Load a prepared ticket CSV."""
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = {"text", "label", "intent"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}")

    return df


def get_labels(df: pd.DataFrame) -> list[str]:
    """Return sorted unique labels."""
    return sorted(df["label"].dropna().unique().tolist())


def explore_dataset() -> None:
    """Print label counts and ten random messages per label."""
    train_df = load_data("train.csv")

    labels = get_labels(train_df)

    print("\nAvailable labels:")
    print(labels)

    print("\nExamples per label:")
    print(train_df["label"].value_counts().sort_index())


if __name__ == "__main__":
    explore_dataset()

"""Select labelled examples for few-shot classification."""

from pathlib import Path

import pandas as pd
from zeroshot.prompt_definition import LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"


def load_few_shot_examples(
    examples_per_label: int = 3,
) -> pd.DataFrame:
    """Select a fixed number of examples from each category."""

    if examples_per_label < 1:
        raise ValueError("examples_per_label must be at least 1.")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

    df = pd.read_csv(TRAIN_PATH)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"Training dataset must contain {required_columns}")

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    selected = []

    for label in LABELS:
        category_examples = df[df["label"] == label]

        if len(category_examples) < examples_per_label:
            raise ValueError(
                f"Not enough examples for {label}. Available: {len(category_examples)}"
            )

        examples = category_examples.sample(
            n=examples_per_label,
            random_state=42,
        )

        selected.append(examples)

    result = pd.concat(selected, ignore_index=True)

    return result[["text", "label"]]

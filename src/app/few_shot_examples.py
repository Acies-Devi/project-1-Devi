"""Select labelled examples for few-shot classification."""

from pathlib import Path

import pandas as pd
from src.app.llm_prompt import LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "few_shot" / "few_shot_examples.csv"

EXAMPLES_PER_LABEL = 3
RANDOM_SEED = 42


def select_few_shot_examples() -> list[dict[str, str]]:
    """Select a fixed number of examples for each category."""

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training dataset not found: {TRAIN_FILE}")

    df = pd.read_csv(TRAIN_FILE)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError("train.csv must contain text and label columns.")

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    df = df[df["text"] != ""]

    examples = []

    for label in LABELS:
        category_data = df[df["label"] == label]

        if len(category_data) < EXAMPLES_PER_LABEL:
            raise ValueError(f"Not enough training examples for {label}.")

        selected = category_data.sample(
            n=EXAMPLES_PER_LABEL,
            random_state=RANDOM_SEED,
        )

        examples.extend(selected[["text", "label"]].to_dict("records"))

    # Save the selected examples for reproducibility.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    examples_df = pd.DataFrame(examples)

    examples_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8",
    )

    print("\nFEW-SHOT EXAMPLE SELECTION")
    print("-" * 40)

    for label in LABELS:
        count = sum(example["label"] == label for example in examples)
        print(f"{label}: {count} examples")

    print(f"\nTotal examples: {len(examples)}")
    print(f"Saved to: {OUTPUT_FILE}")

    return examples


if __name__ == "__main__":
    select_few_shot_examples()

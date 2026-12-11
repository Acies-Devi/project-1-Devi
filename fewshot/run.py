"""Run few-shot classification on test_llm.csv."""

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from fewshot.classifier import (
    INVALID_LABEL,
    classify_ticket,
)
from fewshot.examples import load_few_shot_examples
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from zeroshot.prompt_definition import LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env", override=True)

DATA_PATH = PROJECT_ROOT / "data" / "test_llm.csv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "few_shot"

PREDICTIONS_PATH = OUTPUT_DIR / "few_shot_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "few_shot_metrics.json"
CONFUSION_PATH = OUTPUT_DIR / "few_shot_confusion_matrix.png"
ERRORS_PATH = OUTPUT_DIR / "few_shot_errors.csv"
EXAMPLES_PATH = OUTPUT_DIR / "few_shot_examples.csv"

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

EXAMPLES_PER_LABEL = 3


def calculate_metrics(results: pd.DataFrame) -> dict:
    """Calculate classification and performance metrics."""

    actual = results[LABEL_COLUMN].tolist()
    predicted = results["predicted_label"].tolist()

    total = len(results)

    invalid_count = int((results["status"] == "invalid").sum())

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        actual,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    latencies = results["latency_seconds"]

    total_input_tokens = int(results["input_tokens"].sum())

    total_output_tokens = int(results["output_tokens"].sum())

    input_price = os.getenv("LLM_INPUT_PRICE_PER_MILLION")

    output_price = os.getenv("LLM_OUTPUT_PRICE_PER_MILLION")

    estimated_cost = None
    cost_per_1000 = None

    if input_price and output_price:
        estimated_cost = (
            total_input_tokens * float(input_price) + total_output_tokens * float(output_price)
        ) / 1_000_000

        cost_per_1000 = estimated_cost / total * 1000 if total else 0

    report = classification_report(
        actual,
        predicted,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "approach": "few_shot",
        "model": os.getenv("LLM_MODEL", "unknown"),
        "examples_per_label": EXAMPLES_PER_LABEL,
        "total_few_shot_examples": (EXAMPLES_PER_LABEL * len(LABELS)),
        "total_tickets": total,
        "correct_predictions": int(sum(a == p for a, p in zip(actual, predicted, strict=True))),
        "invalid_predictions": invalid_count,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "average_latency_seconds": float(latencies.mean()),
        "median_latency_seconds": float(latencies.median()),
        "p95_latency_seconds": float(latencies.quantile(0.95)),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "estimated_total_cost_usd": estimated_cost,
        "estimated_cost_per_1000_tickets_usd": cost_per_1000,
        "classification_report": report,
    }


def save_confusion_matrix(results: pd.DataFrame) -> None:
    """Save confusion matrix including invalid predictions."""

    actual = results[LABEL_COLUMN].tolist()
    predicted = results["predicted_label"].tolist()

    matrix_labels = LABELS + [INVALID_LABEL]

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=matrix_labels,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=matrix_labels,
    )

    fig, ax = plt.subplots(figsize=(14, 11))

    display.plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        values_format="d",
    )

    ax.set_title("Few-Shot Ticket Classification Confusion Matrix")

    fig.tight_layout()

    fig.savefig(CONFUSION_PATH, dpi=200)

    plt.close(fig)


def main():
    """Execute the complete few-shot experiment."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = {TEXT_COLUMN, LABEL_COLUMN}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Test dataset is empty.")

    if df[[TEXT_COLUMN, LABEL_COLUMN]].isnull().any().any():
        raise ValueError("Test dataset contains missing text or labels.")

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.upper()

    if not set(df[LABEL_COLUMN].unique()).issubset(set(LABELS)):
        raise ValueError("Test dataset contains labels outside the allowed labels.")

    # Select 3 examples per category from training data.
    examples = load_few_shot_examples(examples_per_label=EXAMPLES_PER_LABEL)

    # Save the exact examples used for reproducibility.
    examples.to_csv(
        EXAMPLES_PATH,
        index=False,
    )

    print("\nFEW-SHOT TICKET CLASSIFICATION")
    print("-----------------------------------")
    print(f"Model: {os.getenv('LLM_MODEL')}")
    print(f"Dataset: {DATA_PATH.name}")
    print(f"Total test tickets: {len(df)}")
    print(f"Examples per category: {EXAMPLES_PER_LABEL}")
    print(f"Total labelled examples: {len(examples)}")

    predictions = []

    experiment_start = time.perf_counter()

    for _index, row in df.iterrows():
        result = classify_ticket(
            ticket_text=str(row[TEXT_COLUMN]),
            examples=examples,
        )

        predictions.append(result)

        processed = len(predictions)

        if processed % 25 == 0 or processed == len(df):
            print(f"Processed: {processed}/{len(df)}")

            partial = df.iloc[:processed].copy()

            partial_results = pd.DataFrame(predictions)

            combined = pd.concat(
                [
                    partial.reset_index(drop=True),
                    partial_results.reset_index(drop=True),
                ],
                axis=1,
            )

            combined.to_csv(
                PREDICTIONS_PATH,
                index=False,
            )

    experiment_time = time.perf_counter() - experiment_start

    results = df.reset_index(drop=True).copy()

    prediction_df = pd.DataFrame(predictions)

    results = pd.concat(
        [results, prediction_df],
        axis=1,
    )

    results.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # Save incorrect predictions, including invalid outputs.
    errors = results[results[LABEL_COLUMN] != results["predicted_label"]].copy()

    errors.to_csv(
        ERRORS_PATH,
        index=False,
    )

    metrics = calculate_metrics(results)

    metrics["total_experiment_time_seconds"] = experiment_time

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    save_confusion_matrix(results)

    print("\nFEW-SHOT RESULTS")
    print("-----------------------------------")
    print(f"Total tickets: {metrics['total_tickets']}")
    print(f"Correct predictions: {metrics['correct_predictions']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Invalid outputs: {metrics['invalid_predictions']}")

    print(f"Average latency: {metrics['average_latency_seconds']:.3f} seconds")

    print(f"P95 latency: {metrics['p95_latency_seconds']:.3f} seconds")

    print(f"Input tokens: {metrics['total_input_tokens']}")
    print(f"Output tokens: {metrics['total_output_tokens']}")

    print(f"Estimated cost per 1000 tickets: {metrics['estimated_cost_per_1000_tickets_usd']}")

    print(f"\nIncorrect predictions: {len(errors)}")

    print("\nFiles saved:")
    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(CONFUSION_PATH)
    print(ERRORS_PATH)
    print(EXAMPLES_PATH)


if __name__ == "__main__":
    main()

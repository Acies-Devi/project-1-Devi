"""Run zero-shot classification on test_llm.csv."""

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from classifier import (
    INVALID_LABEL,
    classify_ticket,
)
from dotenv import load_dotenv
from prompt_definition import LABELS
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "test_llm.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "zero_shot"

PREDICTIONS_PATH = OUTPUT_DIR / "zero_shot_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "zero_shot_metrics.json"
CONFUSION_PATH = OUTPUT_DIR / "zero_shot_confusion_matrix.png"

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"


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

    # Optional model pricing, supplied in .env.
    input_price = os.getenv("LLM_INPUT_PRICE_PER_MILLION")
    output_price = os.getenv("LLM_OUTPUT_PRICE_PER_MILLION")

    estimated_cost = None
    cost_per_1000 = None

    if input_price is not None and output_price is not None:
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
        "approach": "zero_shot",
        "model": os.getenv("LLM_MODEL", "unknown"),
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

    ax.set_title("Zero-Shot Ticket Classification Confusion Matrix")
    fig.tight_layout()

    fig.savefig(CONFUSION_PATH, dpi=200)
    plt.close(fig)


def main():
    """Execute the complete zero-shot experiment."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = {TEXT_COLUMN, LABEL_COLUMN}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required CSV columns: {missing_columns}")

    if df.empty:
        raise ValueError("The test dataset is empty.")

    if df[[TEXT_COLUMN, LABEL_COLUMN]].isnull().any().any():
        raise ValueError("Dataset contains missing ticket text or labels.")

    if not set(df[LABEL_COLUMN].unique()).issubset(set(LABELS)):
        raise ValueError("Dataset contains actual labels outside the allowed labels.")

    print("\nZERO-SHOT TICKET CLASSIFICATION")
    print("-----------------------------------")
    print(f"Model: {os.getenv('LLM_MODEL')}")
    print(f"Dataset: {DATA_PATH.name}")
    print(f"Total tickets: {len(df)}")

    predictions = []

    experiment_start = time.perf_counter()

    for index, row in df.iterrows():
        result = classify_ticket(str(row[TEXT_COLUMN]))

        predictions.append(result)

        processed = index + 1

        if processed % 25 == 0 or processed == len(df):
            print(f"Processed: {processed}/{len(df)}")

        # Save intermediate results so completed requests
        # are not lost if the run is interrupted.
        if processed % 25 == 0 or processed == len(df):
            partial = df.iloc[:processed].copy()

            partial_results = pd.DataFrame(predictions)

            combined = pd.concat(
                [partial.reset_index(drop=True), partial_results.reset_index(drop=True)],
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

    metrics = calculate_metrics(results)

    metrics["total_experiment_time_seconds"] = experiment_time

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    save_confusion_matrix(results)

    print("\nZERO-SHOT RESULTS")
    print("-----------------------------------")
    print(f"Total tickets: {metrics['total_tickets']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Invalid outputs: {metrics['invalid_predictions']}")
    print(f"Average latency: {metrics['average_latency_seconds']:.3f} seconds")
    print(f"P95 latency: {metrics['p95_latency_seconds']:.3f} seconds")
    print(f"Input tokens: {metrics['total_input_tokens']}")
    print(f"Output tokens: {metrics['total_output_tokens']}")
    print(f"Estimated cost per 1000 tickets: {metrics['estimated_cost_per_1000_tickets_usd']}")

    print("\nFiles saved:")
    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(CONFUSION_PATH)


if __name__ == "__main__":
    main()

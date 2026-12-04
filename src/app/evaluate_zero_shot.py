"""Evaluate the zero-shot LLM on the shared test dataset."""

import json
from pathlib import Path

import pandas as pd
from src.app.llm_prompt import LABELS

from app.llm_classifier import (
    classify_zero_shot,
    create_groq_client,
)
from app.metrics import evaluate_classifier

# Project paths.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = PROJECT_ROOT / "data" / "test_llm.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "zero_shot"

# Start with 5 tickets. Change to None for all 500.
PILOT_SIZE = None


def main():
    """Run zero-shot evaluation."""

    print("\nZERO-SHOT CLASSIFIER EVALUATION")
    print("=" * 50)

    # Load test data.
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

    df = pd.read_csv(TEST_FILE)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError("test_llm.csv must contain text and label columns.")

    df = df.dropna(subset=["text", "label"]).copy()

    # Run pilot or full evaluation.
    if PILOT_SIZE is not None:
        df = df.head(PILOT_SIZE)

    print(f"Tickets to evaluate: {len(df)}")

    # Create Groq client.
    client, model = create_groq_client()

    predictions = []
    raw_responses = []
    validity = []
    input_tokens = []
    output_tokens = []
    latencies = []

    # Classify each ticket.
    for index, row in enumerate(
        df.itertuples(index=False),
        start=1,
    ):
        result = classify_zero_shot(
            ticket_text=row.text,
            client=client,
            model=model,
        )

        predictions.append(result["prediction"])
        raw_responses.append(result["raw_response"])
        validity.append(result["is_valid"])
        input_tokens.append(result["input_tokens"])
        output_tokens.append(result["output_tokens"])
        latencies.append(result["latency_seconds"])

        print(
            f"[{index}/{len(df)}] "
            f"Actual: {row.label} | "
            f"Predicted: {result['prediction']} | "
            f"Valid: {result['is_valid']}"
        )

    # Save individual predictions and measurements.
    results_df = pd.DataFrame(
        {
            "text": df["text"].tolist(),
            "actual_label": df["label"].tolist(),
            "predicted_label": predictions,
            "raw_response": raw_responses,
            "is_valid": validity,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": latencies,
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = OUTPUT_DIR / "zero_shot_predictions.csv"

    results_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8",
    )

    print(f"\nPredictions saved to: {predictions_path}")

    # Evaluate using the shared metrics function.
    evaluation = evaluate_classifier(
        y_true=df["label"].tolist(),
        y_pred=predictions,
        labels=LABELS,
        output_dir=OUTPUT_DIR,
        approach="zero_shot_groq",
        details={
            "provider": "Groq",
            "model": model,
            "classification_type": "Zero-shot",
            "training_examples_in_prompt": 0,
        },
    )

    # Save token and latency summary.
    performance = {
        "model": model,
        "total_requests": len(df),
        "total_input_tokens": sum(input_tokens),
        "total_output_tokens": sum(output_tokens),
        "average_latency_seconds": (sum(latencies) / len(latencies) if latencies else 0),
        "median_latency_seconds": (float(pd.Series(latencies).median()) if latencies else 0),
    }

    performance_path = OUTPUT_DIR / "zero_shot_performance.json"

    performance_path.write_text(
        json.dumps(performance, indent=4),
        encoding="utf-8",
    )

    print(f"Performance saved to: {performance_path}")

    print("\nZERO-SHOT EVALUATION COMPLETED")
    print(f"Accuracy: {evaluation['accuracy']:.4f}")
    print(f"Macro F1: {evaluation['macro_f1']:.4f}")
    print(f"Invalid predictions: {evaluation['invalid_predictions']}")


if __name__ == "__main__":
    main()

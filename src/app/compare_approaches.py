"""Compare baseline, zero-shot, and few-shot classifiers on the same 149 tickets."""

import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

LABELS = [
    "ACCOUNT",
    "CANCEL",
    "CONTACT",
    "DELIVERY",
    "FEEDBACK",
    "INVOICE",
    "ORDER",
    "PAYMENT",
    "REFUND",
    "SHIPPING",
    "SUBSCRIPTION",
]

INVALID = "__INVALID__"
EVALUATION_SIZE = 149

ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = ROOT / "data" / "test_llm.csv"
BASELINE_MODEL_FILE = ROOT / "artifacts" / "best_baseline.joblib"
ZERO_SHOT_FILE = ROOT / "artifacts" / "zero_shot" / "zero_shot_predictions.csv"
FEW_SHOT_LOG_FILE = ROOT / "artifacts" / "few_shot" / "a.txt"

OUTPUT_DIR = ROOT / "artifacts" / "comparison_149"


def normalize_prediction(prediction: str) -> str:
    """Convert unknown or invalid predictions to the INVALID label."""
    normalized = str(prediction).strip().upper()

    if normalized not in LABELS:
        return INVALID

    return normalized


def extract_few_shot_predictions(log_file: Path) -> list[dict]:
    """Recover completed few-shot predictions from the saved terminal log."""
    log_text = log_file.read_text(encoding="utf-8")

    pattern = re.compile(
        r"\[(\d+)/500\]\s+Actual:\s+(\S+)\s+"
        r"\|\s+Predicted:\s+(\S+)\s+"
        r"\|\s+Valid:\s+(True|False)"
    )

    predictions = []

    for match in pattern.finditer(log_text):
        ticket_number, actual, predicted, valid = match.groups()

        predictions.append(
            {
                "ticket_number": int(ticket_number),
                "actual_label": actual,
                "predicted_label": normalize_prediction(predicted),
                "is_valid": valid == "True",
            }
        )

    return predictions


def calculate_metrics(
    actual: list[str],
    predicted: list[str],
) -> dict:
    """Calculate common classification metrics."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "invalid_predictions": sum(prediction == INVALID for prediction in predicted),
        "classification_report": classification_report(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=LABELS + [INVALID],
        ).tolist(),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCOMPARING THREE CLASSIFIERS")
    print("=" * 55)

    # 1. Load the same first 149 test tickets for every approach.
    test_data = pd.read_csv(TEST_FILE).head(EVALUATION_SIZE)

    if len(test_data) != EVALUATION_SIZE:
        raise ValueError("The test dataset contains fewer than 149 rows.")

    texts = test_data["text"].astype(str).tolist()
    actual = test_data["label"].astype(str).str.upper().tolist()

    # 2. Generate baseline predictions using the saved model.
    baseline_model = joblib.load(BASELINE_MODEL_FILE)
    baseline_predictions = [
        normalize_prediction(prediction) for prediction in baseline_model.predict(texts)
    ]

    # 3. Load the first 149 zero-shot predictions.
    zero_shot_data = pd.read_csv(ZERO_SHOT_FILE).head(EVALUATION_SIZE)

    if len(zero_shot_data) != EVALUATION_SIZE:
        raise ValueError("There are fewer than 149 zero-shot predictions.")

    if (
        not test_data["text"]
        .reset_index(drop=True)
        .equals(zero_shot_data["text"].reset_index(drop=True))
    ):
        raise ValueError("Zero-shot ticket texts do not match the test data.")

    if not actual == (zero_shot_data["actual_label"].astype(str).str.upper().tolist()):
        raise ValueError("Zero-shot actual labels do not match the test data.")

    zero_shot_predictions = [
        normalize_prediction(prediction) for prediction in zero_shot_data["predicted_label"]
    ]

    # 4. Recover the few-shot predictions from a.txt.
    few_shot_records = extract_few_shot_predictions(FEW_SHOT_LOG_FILE)

    if len(few_shot_records) != EVALUATION_SIZE:
        raise ValueError(
            f"Expected {EVALUATION_SIZE} few-shot predictions, "
            f"but recovered {len(few_shot_records)} from a.txt."
        )

    few_shot_actual = [record["actual_label"].upper() for record in few_shot_records]

    if actual != few_shot_actual:
        raise ValueError("Few-shot actual labels do not match the first 149 test rows.")

    few_shot_predictions = [record["predicted_label"] for record in few_shot_records]

    # 5. Calculate metrics for all three approaches.
    approaches = {
        "baseline": baseline_predictions,
        "zero_shot": zero_shot_predictions,
        "few_shot": few_shot_predictions,
    }

    summary = {}
    combined = pd.DataFrame(
        {
            "text": texts,
            "actual_label": actual,
        }
    )

    for approach, predictions in approaches.items():
        metrics = calculate_metrics(actual, predictions)

        summary[approach] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "invalid_predictions": metrics["invalid_predictions"],
        }

        combined[f"{approach}_prediction"] = predictions

        report_file = OUTPUT_DIR / f"{approach}_report.txt"
        report_file.write_text(
            metrics["classification_report"],
            encoding="utf-8",
        )

        matrix_file = OUTPUT_DIR / f"{approach}_confusion_matrix.csv"
        matrix = pd.DataFrame(
            metrics["confusion_matrix"],
            index=LABELS + [INVALID],
            columns=LABELS + [INVALID],
        )
        matrix.to_csv(matrix_file)

        print(f"\n{approach.upper()}")
        print("-" * 40)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Invalid predictions: {metrics['invalid_predictions']}")

    # 6. Save the combined predictions and comparison summary.
    combined.to_csv(
        OUTPUT_DIR / "all_predictions.csv",
        index=False,
    )

    summary_file = OUTPUT_DIR / "comparison_metrics.json"
    summary_file.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nCOMPARISON SUMMARY")
    print("=" * 55)
    print(f"{'Approach':<15} {'Accuracy':>12} {'Macro F1':>12} {'Invalid':>10}")

    for approach, metrics in summary.items():
        print(
            f"{approach:<15} "
            f"{metrics['accuracy']:>12.4f} "
            f"{metrics['macro_f1']:>12.4f} "
            f"{metrics['invalid_predictions']:>10}"
        )

    print(f"\nSaved comparison files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

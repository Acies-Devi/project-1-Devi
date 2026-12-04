"""Shared evaluation metrics for all ticket classifiers."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

INVALID_LABEL = "__INVALID__"


def evaluate_classifier(
    y_true,
    y_pred,
    labels: list[str],
    output_dir: Path,
    approach: str,
    details: dict | None = None,
) -> dict:
    """Evaluate a classifier and save a complete text report."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = [str(label).strip().upper() for label in y_true]
    y_pred = list(y_pred)
    details = details or {}

    if not y_true:
        raise ValueError("Evaluation dataset cannot be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths.")

    # Normalize and validate the allowed labels.
    labels = [label.strip().upper() for label in labels]

    if len(labels) != len(set(labels)):
        raise ValueError("Allowed labels must be unique.")

    allowed_labels = set(labels)

    unknown_actual_labels = set(y_true) - allowed_labels

    if unknown_actual_labels:
        raise ValueError(f"Unknown actual labels found: {unknown_actual_labels}")

    # Normalize predictions and identify invalid outputs.
    normalized_predictions = []

    for prediction in y_pred:
        if prediction is None:
            normalized_predictions.append(INVALID_LABEL)
            continue

        normalized = str(prediction).strip().upper()

        if normalized in allowed_labels:
            normalized_predictions.append(normalized)
        else:
            normalized_predictions.append(INVALID_LABEL)

    # Include INVALID in the confusion matrix.
    matrix_labels = labels + [INVALID_LABEL]

    # Calculate overall accuracy.
    accuracy = accuracy_score(
        y_true,
        normalized_predictions,
    )

    # Calculate precision, recall and F1 for each actual category.
    precisions, recalls, f1_scores, supports = precision_recall_fscore_support(
        y_true,
        normalized_predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )

    # Macro F1 averages only the 11 actual ticket categories.
    macro_f1 = float(f1_scores.mean())

    per_class_metrics = {}

    for index, label in enumerate(labels):
        per_class_metrics[label] = {
            "precision": float(precisions[index]),
            "recall": float(recalls[index]),
            "f1_score": float(f1_scores[index]),
            "support": int(supports[index]),
        }

    # Count correct, incorrect and invalid predictions.
    correct = sum(
        actual == predicted
        for actual, predicted in zip(
            y_true,
            normalized_predictions,
            strict=True,
        )
    )

    total = len(y_true)
    incorrect = total - correct
    invalid_count = normalized_predictions.count(INVALID_LABEL)

    # Classification report for the 11 actual categories.
    report = classification_report(
        y_true,
        normalized_predictions,
        labels=labels,
        target_names=labels,
        zero_division=0,
    )

    # Confusion matrix includes the INVALID prediction column.
    matrix = confusion_matrix(
        y_true,
        normalized_predictions,
        labels=matrix_labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual: {label}" for label in matrix_labels],
        columns=[f"Predicted: {label}" for label in matrix_labels],
    )

    # Add model-specific information without assuming
    # that every classifier uses the same algorithm.
    details_text = "\n".join(
        f"{key.replace('_', ' ').title():25} {value}" for key, value in details.items()
    )

    if not details_text:
        details_text = "No additional details provided."

    # Build the evaluation report.
    report_text = f"""
                 MODEL EVALUATION REPORT

1. MODEL INFORMATION
--------------------
Model name:              {approach}

{details_text}

2. PREDICTION SUMMARY
---------------------
Total predictions:       {total}
Correct predictions:     {correct}
Incorrect predictions:   {incorrect}
Invalid predictions:     {invalid_count}

3. OVERALL PERFORMANCE
----------------------
Accuracy:                {accuracy:.6f} ({accuracy * 100:.2f}%)
Macro F1:                 {macro_f1:.6f} ({macro_f1 * 100:.2f}%)

4. PER-CLASS PERFORMANCE
------------------------
{report}

5. CONFUSION MATRIX
-------------------
Rows    = Actual labels
Columns = Predicted labels

{matrix_df.to_string()}

                    END OF REPORT
"""

    report_path = output_dir / f"{approach}_report.txt"

    report_path.write_text(
        report_text,
        encoding="utf-8",
    )

    results = {
        "approach": approach,
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "invalid_predictions": invalid_count,
        "total_predictions": total,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": matrix_labels,
        "report_path": str(report_path),
    }

    print(f"\nCompleted evaluation: {approach}")
    print(f"Correct predictions: {correct}/{total}")
    print(f"Incorrect predictions: {incorrect}/{total}")
    print(f"Invalid predictions: {invalid_count}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Report saved to: {report_path}")

    return results

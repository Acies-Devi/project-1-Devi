from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

INVALID_LABEL = "__INVALID__"


def evaluate_classifier(
    y_true,
    y_pred,
    labels: list[str],
    output_dir: Path,
    approach: str,
    details: dict,
) -> dict:
    """Evaluate a classifier and save one complete text report."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = list(y_true)
    y_pred = list(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths.")

    # Convert predictions outside the allowed labels into INVALID_LABEL.
    allowed_labels = set(labels)
    normalized_predictions = [
        prediction if prediction in allowed_labels else INVALID_LABEL for prediction in y_pred
    ]

    # Include invalid predictions in the evaluation.
    matrix_labels = labels + [INVALID_LABEL]

    # Calculate overall metrics.
    accuracy = accuracy_score(y_true, normalized_predictions)

    class_f1_scores = f1_score(
        y_true,
        normalized_predictions,
        labels=matrix_labels,
        average=None,
        zero_division=0,
    )

    # Macro F1 averages the scores for actual ticket labels only.
    macro_f1 = float(class_f1_scores[: len(labels)].mean())

    # Count correct and incorrect predictions.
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

    # Detailed classification report.
    report = classification_report(
        y_true,
        normalized_predictions,
        labels=matrix_labels,
        zero_division=0,
    )

    # Confusion matrix.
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

    # Build a readable report.
    report_text = f"""
                 MODEL EVALUATION REPORT

1. MODEL INFORMATION
--------------------
Model name:             {approach}
Algorithm:              {details["algorithm"]}
Feature extraction:     {details["feature_extraction"]}
N-gram range:           {details["ngram_range"]}
Sublinear TF:           {details["sublinear_tf"]}
Maximum features:       {details["max_features"]}

2. DATASET INFORMATION
----------------------
Training dataset:       train.csv
Training rows:          {details["training_rows"]}

Validation dataset:     val.csv
Validation rows:        {details["validation_rows"]}

3. PREDICTION SUMMARY
---------------------
Total predictions:      {total}
Correct predictions:    {correct}
Incorrect predictions:  {incorrect}
Invalid predictions:    {invalid_count}

4. OVERALL PERFORMANCE
----------------------
Accuracy:               {accuracy:.6f} ({accuracy * 100:.2f}%)
Macro F1:                {macro_f1:.6f} ({macro_f1 * 100:.2f}%)

5. CLASSIFICATION REPORT
------------------------
{report}

6. CONFUSION MATRIX
-------------------
Rows    = Actual labels
Columns = Predicted labels

{matrix_df.to_string()}

                    END OF REPORT
"""

    report_path = output_dir / f"{approach}_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    results = {
        "approach": approach,
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "invalid_predictions": invalid_count,
        "total_predictions": total,
        "report_path": str(report_path),
    }

    print(f"\nCompleted evaluation: {approach}")
    print(f"Correct predictions: {correct}/{total}")
    print(f"Incorrect predictions: {incorrect}/{total}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Report saved to: {report_path}")

    return results

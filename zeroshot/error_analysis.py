"""Error analysis for zero-shot ticket classification."""

from pathlib import Path

import pandas as pd
from classifier import INVALID_LABEL

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "zero_shot"

PREDICTIONS_PATH = OUTPUT_DIR / "zero_shot_predictions.csv"
ERRORS_PATH = OUTPUT_DIR / "zero_shot_errors.csv"
REPORT_PATH = OUTPUT_DIR / "zero_shot_error_analysis.md"


def main():
    """Generate zero-shot classification error analysis."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError("Run zero-shot classification before error analysis.")

    results = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "text",
        "label",
        "predicted_label",
        "status",
    }

    missing = required_columns - set(results.columns)

    if missing:
        raise ValueError(f"Missing columns in predictions: {missing}")

    # Incorrect predictions include invalid outputs.
    errors = results[results["label"] != results["predicted_label"]].copy()

    invalid = results[results["status"] == "invalid"].copy()

    errors.to_csv(
        ERRORS_PATH,
        index=False,
    )

    total = len(results)
    total_errors = len(errors)
    invalid_count = len(invalid)

    # Actual and predicted category combinations.
    valid_errors = errors[errors["predicted_label"] != INVALID_LABEL]

    confusion_pairs = (
        valid_errors.groupby(["label", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    category_errors = errors.groupby("label").size().sort_values(ascending=False)

    error_rate = total_errors / total * 100 if total else 0

    lines = [
        "# Zero-Shot Classification Error Analysis",
        "",
        "## 1. Overall results",
        "",
        f"- Total tickets: {total}",
        f"- Incorrect predictions: {total_errors}",
        f"- Invalid outputs: {invalid_count}",
        f"- Overall error rate: {error_rate:.2f}%",
        "",
        "Invalid outputs are included in the incorrect predictions.",
        "",
        "## 2. Most frequent category confusions",
        "",
    ]

    if confusion_pairs.empty:
        lines.append("No valid-label category confusions were found.")
    else:
        lines.append(confusion_pairs.head(10).to_string(index=False))

    lines.extend(
        [
            "",
            "## 3. Errors by actual category",
            "",
        ]
    )

    if category_errors.empty:
        lines.append("No classification errors were found.")
    else:
        lines.append(category_errors.to_string())

    lines.extend(
        [
            "",
            "## 4. Invalid outputs",
            "",
            f"Total invalid outputs: {invalid_count}",
            "",
        ]
    )

    if invalid_count:
        for _, row in invalid.head(10).iterrows():
            lines.append(
                f"- Actual: {row['label']} | "
                f"Raw response: {row.get('raw_response', '')} | "
                f"Ticket: {row['text']}"
            )
    else:
        lines.append("No invalid outputs were found.")

    lines.extend(
        [
            "",
            "## 5. Sample classification errors",
            "",
        ]
    )

    if errors.empty:
        lines.append("No classification errors were found.")
    else:
        for _, row in errors.head(20).iterrows():
            lines.extend(
                [
                    f"### Actual: {row['label']} | Predicted: {row['predicted_label']}",
                    "",
                    f"Ticket: {row['text']}",
                    "",
                ]
            )

    lines.extend(
        [
            "",
            "## 6. Recommendations",
            "",
            "Review the most frequent category confusions and "
            "identify whether the category definitions need clarification.",
            "",
            "If invalid responses occur, improve output-format instructions "
            "and consider using structured output where supported.",
            "",
            "For recurring category confusion, review the relevant "
            "classification examples and category boundaries.",
            "",
            "These recommendations should be updated after reviewing the actual ticket examples.",
        ]
    )

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nERROR ANALYSIS COMPLETED")
    print("-----------------------------------")
    print(f"Total errors: {total_errors}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Error rate: {error_rate:.2f}%")

    print("\nFiles generated:")
    print(ERRORS_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()

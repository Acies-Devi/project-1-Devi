"""Extract incorrect predictions for error analysis."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "artifacts" / "comparison" / "all_predictions.csv"

OUTPUT_DIR = ROOT / "artifacts" / "error_analysis"

APPROACHES = {
    "baseline": "baseline_prediction",
    "zero_shot": "zero_shot_prediction",
    "few_shot": "few_shot_prediction",
}


def extract_errors(data: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    """Return tickets where predicted labels differ from actual labels."""

    errors = data[data["actual_label"].str.upper() != data[prediction_column].str.upper()].copy()

    errors = errors[["text", "actual_label", prediction_column]].rename(
        columns={prediction_column: "predicted_label"}
    )

    # These fields will be completed during error review.
    errors["error_theme"] = ""
    errors["explanation"] = ""

    return errors


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT_FILE)

    print("\nERROR ANALYSIS")
    print("=" * 55)
    print(f"Total tickets evaluated: {len(data)}")

    summary = {}

    for approach, prediction_column in APPROACHES.items():
        errors = extract_errors(data, prediction_column)

        output_file = OUTPUT_DIR / f"{approach}_errors.csv"
        errors.to_csv(output_file, index=False)

        summary[approach] = {
            "total_tickets": len(data),
            "incorrect_predictions": len(errors),
            "correct_predictions": len(data) - len(errors),
            "errors_to_review": min(len(errors), 20) if len(errors) >= 20 else len(errors),
        }

        print(f"\n{approach.upper()}")
        print("-" * 40)
        print(f"Incorrect predictions: {len(errors)}")
        print(f"Errors to review: {summary[approach]['errors_to_review']}")
        print(f"Saved to: {output_file}")

        if not errors.empty:
            print("\nFirst 5 errors:")
            print(errors.head(5).to_string(index=False))

    summary_file = OUTPUT_DIR / "error_summary.json"

    import json

    summary_file.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nError extraction completed.")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

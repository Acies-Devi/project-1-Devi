import json
from pathlib import Path

import joblib
import pandas as pd

from app.metrics import evaluate_classifier

# 1. PROJECT CONFIGURATION
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "best_baseline.joblib"

TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "val.csv"
TEST_PATH = DATA_DIR / "test.csv"
TEST_LLM_PATH = DATA_DIR / "test_llm.csv"


# All permitted ticket categories.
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


# 2. EVALUATE ONE DATASET
def evaluate_dataset(
    model,
    dataset_path: Path,
    dataset_name: str,
    output_dir: Path,
    model_details: dict,
) -> dict:
    """
    Load an unseen dataset, generate predictions,
    and evaluate the model using the shared metrics function.
    """

    print("\n" + "=" * 65)
    print(f"EVALUATING ON {dataset_name.upper()}")
    print("=" * 65)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Load the dataset.
    df = pd.read_csv(dataset_path)

    # Validate required columns.
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns in {dataset_name}: {missing_columns}")

    # Input features: ticket text only.
    X_test = df["text"].fillna("").astype(str)

    # Actual labels are kept separately for evaluation.
    y_test = df["label"].astype(str).str.strip().str.upper()

    # Validate actual labels.
    unknown_labels = sorted(set(y_test) - set(LABELS))

    if unknown_labels:
        raise ValueError(f"Unexpected actual labels: {unknown_labels}")

    # Generate predictions.
    # The model receives only X_test, not actual labels.
    predictions = model.predict(X_test)

    print(f"Test rows loaded: {len(df)}")
    print("Predictions generated successfully.")

    # Prepare all details required by metrics.py.
    evaluation_details = {
        **model_details,
        "dataset": dataset_name,
        "evaluation_rows": len(df),
    }

    # Call the existing shared evaluation function.
    result = evaluate_classifier(
        y_true=y_test.tolist(),
        y_pred=predictions.tolist(),
        labels=LABELS,
        output_dir=output_dir,
        approach="tfidf_logistic_regression",
        details=evaluation_details,
    )

    return result


# 3. MAIN TESTING FUNCTION
def main():

    print("Loading the best baseline model...")

    # Check model availability.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}\nRun your baseline training script first."
        )

    # Load the previously trained model.
    model = joblib.load(MODEL_PATH)

    print("\nLoaded best baseline model:")
    print(model)

    # Get the selected model configuration.
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    # Read dataset sizes for reporting.
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    # These details are required by metrics.py.
    model_details = {
        "algorithm": "LogisticRegression",
        "feature_extraction": "TfidfVectorizer",
        "ngram_range": vectorizer.ngram_range,
        "sublinear_tf": vectorizer.sublinear_tf,
        "max_features": vectorizer.max_features,
        "logistic_regression_max_iter": classifier.max_iter,
        "training_rows": len(train_df),
        "validation_rows": len(val_df),
        "selected_using": "Validation dataset",
    }

    print("\nSelected model configuration:")

    for key, value in model_details.items():
        print(f"{key}: {value}")

    # 4. TEST ON FULL test.csv

    full_test_result = evaluate_dataset(
        model=model,
        dataset_path=TEST_PATH,
        dataset_name="Full test dataset",
        output_dir=ARTIFACTS_DIR / "test_full",
        model_details=model_details,
    )

    # 5. TEST ON SHARED test_llm.csv

    shared_test_result = evaluate_dataset(
        model=model,
        dataset_path=TEST_LLM_PATH,
        dataset_name="Shared LLM test dataset",
        output_dir=ARTIFACTS_DIR / "test_llm",
        model_details=model_details,
    )

    # 6. SAVE COMBINED RESULTS

    combined_results = {
        "model": "TF-IDF + Logistic Regression",
        "configuration": model_details,
        "full_test": full_test_result,
        "shared_llm_test": shared_test_result,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    combined_path = ARTIFACTS_DIR / "baseline_test_results.json"

    combined_path.write_text(
        json.dumps(combined_results, indent=4, default=str),
        encoding="utf-8",
    )

    # 7. PRINT FINAL SUMMARY

    print("\n" + "=" * 65)
    print("BASELINE TESTING COMPLETED")
    print("=" * 65)

    print("\nFULL TEST DATASET")
    print(f"Accuracy: {full_test_result['accuracy']:.4f}")
    print(f"Macro F1: {full_test_result['macro_f1']:.4f}")
    print(
        f"Correct: {full_test_result['correct_predictions']}"
        f"/{full_test_result['total_predictions']}"
    )

    print("\nSHARED LLM TEST DATASET")
    print(f"Accuracy: {shared_test_result['accuracy']:.4f}")
    print(f"Macro F1: {shared_test_result['macro_f1']:.4f}")
    print(
        f"Correct: {shared_test_result['correct_predictions']}"
        f"/{shared_test_result['total_predictions']}"
    )

    print("\nCombined results saved to:")
    print(combined_path)


if __name__ == "__main__":
    main()

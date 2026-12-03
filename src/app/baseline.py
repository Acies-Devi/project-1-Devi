import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.metrics import evaluate_classifier

DATA_DIR = Path("data")
ARTIFACT_DIR = Path("artifacts")
SEED = 42

CONFIGURATIONS = [
    {
        "name": "word_unigram",
        "ngram_range": (1, 1),
        "sublinear_tf": False,
    },
    {
        "name": "word_bigram",
        "ngram_range": (1, 2),
        "sublinear_tf": False,
    },
    {
        "name": "word_bigram_sublinear",
        "ngram_range": (1, 2),
        "sublinear_tf": True,
    },
]


def load_dataset(filename: str) -> pd.DataFrame:
    """Load a ticket dataset and check its required columns."""

    path = DATA_DIR / filename
    df = pd.read_csv(path)

    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"{filename} is missing columns: {sorted(missing_columns)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    return df


def build_pipeline(
    ngram_range: tuple[int, int],
    sublinear_tf: bool,
) -> Pipeline:
    """Create the TF-IDF and Logistic Regression pipeline."""

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=sublinear_tf,
                    max_features=100_000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    train_df = load_dataset("train.csv")
    val_df = load_dataset("val.csv")

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_val = val_df["text"]
    y_val = val_df["label"]

    labels = sorted(y_train.unique())

    unknown_val_labels = set(y_val.unique()) - set(labels)
    if unknown_val_labels:
        raise ValueError(
            f"Validation data contains labels not found in training data: "
            f"{sorted(unknown_val_labels)}"
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    experiment_results = []
    best_model = None
    best_config = None
    best_score = -1.0

    for config in CONFIGURATIONS:
        print(f"\nTraining configuration: {config['name']}")

        model = build_pipeline(
            ngram_range=config["ngram_range"],
            sublinear_tf=config["sublinear_tf"],
        )

        # Fit only on the training dataset.
        model.fit(X_train, y_train)

        # Use validation data only to compare configurations.
        predictions = model.predict(X_val)

        scores = evaluate_classifier(
            y_true=y_val,
            y_pred=predictions,
            labels=labels,
            output_dir=ARTIFACT_DIR / "validation",
            approach=config["name"],
            details={
                "algorithm": "Logistic Regression",
                "feature_extraction": "TF-IDF",
                "ngram_range": config["ngram_range"],
                "sublinear_tf": config["sublinear_tf"],
                "max_features": 100_000,
                "training_rows": len(X_train),
                "validation_rows": len(X_val),
            },
        )

        experiment_results.append(
            {
                "configuration": config,
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
            }
        )

        if scores["macro_f1"] > best_score:
            best_score = scores["macro_f1"]
            best_model = model
            best_config = config

    # Save the best model selected using validation macro F1.
    model_path = ARTIFACT_DIR / "best_baseline.joblib"
    joblib.dump(best_model, model_path)

    # Save the experiment comparison.
    with (ARTIFACT_DIR / "baseline_experiments.json").open("w", encoding="utf-8") as file:
        json.dump(experiment_results, file, indent=4)

    with (ARTIFACT_DIR / "best_baseline_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_configuration": best_config,
                "validation_macro_f1": best_score,
            },
            file,
            indent=4,
        )

    print("\nBaseline experiments completed.")
    print(f"Best configuration: {best_config['name']}")
    print(f"Best validation macro F1: {best_score:.4f}")
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()

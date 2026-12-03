"""Download the Bitext customer support dataset and split it for Project 1.

Run once per learner:
    pip install pandas scikit-learn datasets
    python prepare_tickets.py

Writes, next to this file:
    train.csv, val.csv, test.csv   columns: text, label, intent
    test_llm.csv                   a 500-row stratified sample of test.csv for the LLM
                                   runs, so API costs stay small

Source: bitext/Bitext-customer-support-llm-chatbot-training-dataset on Hugging Face
(license CDLA-Sharing-1.0). "label" is the dataset's high-level category, which is
the Project 1 target; "intent" is the finer label, useful for the stretch scope.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
HF_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
SEED = 42
LLM_SAMPLE = 500


def load_raw() -> pd.DataFrame:
    url = (
            "https://huggingface.co/datasets/"
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
            "resolve/main/"
            "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
        )
    
    return pd.read_csv(url)


def prepare(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = raw.rename(columns={"instruction": "text", "category": "label"})[
        ["text", "label", "intent"]
    ]
    df = df.dropna().drop_duplicates(subset="text").reset_index(drop=True)

    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    if len(test) > LLM_SAMPLE:
        test_llm, _ = train_test_split(
            test, train_size=LLM_SAMPLE, stratify=test["label"], random_state=SEED
        )
    else:
        test_llm = test
    return {"train": train, "val": val, "test": test, "test_llm": test_llm}


def main() -> None:
    splits = prepare(load_raw())
    for name, part in splits.items():
        part.to_csv(HERE / f"{name}.csv", index=False)
        print(f"{name:9s} {len(part):6d} rows")
    print("Labels:", sorted(splits["train"]["label"].unique()))


if __name__ == "__main__":
    main()

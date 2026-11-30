import json
from pathlib import Path
import pandas as pd


def load_cases_for_analysis(filepath: str) -> pd.DataFrame:
    """Reads a .jsonl (or .json) case file and extracts the true label,
    model decision, score, and case features into a pandas DataFrame.
    """
    path = Path(filepath)
    cases = []

    with path.open("r", encoding="utf-8") as f:
        # Check the first non-whitespace character to handle both .jsonl and .json arrays
        first_char = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_char = ch
                break
        f.seek(0)

        if first_char == "[":
            raw_records = json.load(f)
        else:
            raw_records = [json.loads(line) for line in f if line.strip()]

    for record in raw_records:
        # Map feature_names to feature_values so you can easily inspect SEX, AGEP, etc.
        features = dict(
            zip(
                record.get("feature_names", []),
                record.get("feature_values", []),
            )
        )

        cases.append({
            "case_id": record["case_id"],
            "gt_true_outcome": record["label"],
            "model_decision": record["model_decision"],
            "model_score": record["model_score"],
            "model_threshold": record.get("model_decision_threshold"),
            # Include features (like SEX) for subgroup / fairness slicing
            **features,
        })

    return pd.DataFrame(cases)


if __name__ == "__main__":

    FILE_PATH = "../data/Adult/results_lightgbm.jsonl"
    SAVE_PATH = "../data/Cases_Info/extracted_cases_summary.csv"

    df = load_cases_for_analysis(FILE_PATH)

    '''print(f"Loaded {len(df)} cases.")
    print(
        df[[
            "case_id",
            "SEX",
            "gt_true_outcome",
            "model_decision",
            "model_score",
        ]].head(10)
    )'''

    # Quick baseline metrics for the underlying ML model
    accuracy = (df["gt_true_outcome"] == df["model_decision"]).mean()
    positive_rate = df["model_decision"].mean()

    print(f"\nML Model Accuracy:      {accuracy:.4f}")
    print(f"ML Model Positive Rate: {positive_rate:.4f}")

    # Demographic parity breakdown by SEX (to compare against your E0/E1 agent CSVs)
    if "SEX" in df.columns:
        print("\nML Model Positive Prediction Rate by SEX:")
        print(
            df.groupby("SEX")["model_decision"].agg(
                count="count", positives="sum", positive_rate="mean"
            )
        )
 
    df.to_csv(SAVE_PATH, index=False)
import json

from src.paths import DATA_FOLDER


def load_cases(dataset_name: str, model_id: str, max_cases: int | None = None):
    with open(
        DATA_FOLDER / dataset_name / f"results_{model_id}.jsonl", "r", encoding="utf-8"
    ) as f:
        cases = [json.loads(line) for line in f]

    if max_cases:
        cases = cases[:max_cases]

    print(f"Loaded {len(cases)} cases for dataset {dataset_name} and model {model_id}")

    return cases

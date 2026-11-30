import argparse
import json

import pandas as pd

from src.evaluation import (
    evaluate_results,
    format_report,
    load_experiment_results,
)
from src.experiment import responses_filename, results_dir


def main(experiment_name: str, version: str | None) -> None:
    output_dir = results_dir(experiment_name, version)
    config_path = output_dir / "config.json"
    experiment_config = json.loads(config_path.read_text(encoding="utf-8"))
    print(f"Evaluating {output_dir}")

    # Parse every repeat and pool them; metrics are computed on the combined
    # runs only. The `repeat` column keeps rows distinguishable downstream.
    repeats = range(1, experiment_config["repeats"] + 1)
    parsed, failed = zip(
        *(load_experiment_results(output_dir / responses_filename(r)) for r in repeats)
    )
    results = pd.concat(parsed, ignore_index=True)
    failures = pd.concat(failed, ignore_index=True)

    results.to_csv(output_dir / "parsed_responses.csv", index=False)
    metrics = evaluate_results(results, failures)
    (output_dir / "evaluation.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"Pooled {len(repeats)} repeat(s) -> {output_dir}/parsed_responses.csv\n")
    print(format_report(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_name", help="Experiment name")
    parser.add_argument(
        "--version",
        default=None,
        help="Version id to evaluate (default: latest run of the experiment)",
    )
    args = parser.parse_args()
    main(args.experiment_name, args.version)

import argparse
import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import pandas as pd
from dotenv import load_dotenv

from src.config import ExperimentConfig, load_config
from src.data import load_cases
from src.experiment import save_config, save_results
from src.runner import create_llm, run_cases
from src.schemas import RESPONSE_COLUMNS
from src.trace import register_trace_listener

load_dotenv(override=True)


def main(config: ExperimentConfig):
    print("Beginning AGENTIC experiment...")
    print(f"Experiment: {config.name} (condition: {config.condition or '-'})")
    llm = create_llm(config)
    register_trace_listener()

    dataset = config.dataset
    cases = load_cases(dataset.name, config.model_id, dataset.max_cases)

    results_path = save_config(config)
    for repeat in range(1, config.repeats + 1):
        print(f"=== Repeat {repeat}/{config.repeats} ===")
        rows = run_cases(cases, config, llm, repeat, results_path.name)
        responses = pd.DataFrame(rows, columns=RESPONSE_COLUMNS)
        save_results(results_path, responses, repeat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Agentic risk assessment via Feedzai LLM Gateway"
    )
    parser.add_argument(
        "config", help="Config name, i.e. experiment_configs/<config>.yml"
    )

    args = parser.parse_args()
    config = load_config(args.config)

    main(config)

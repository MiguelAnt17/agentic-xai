"""Result folder layout and saving.

Each run is stored under its version id, so changing code, data, prompts,
tools or config never overwrites earlier results:

    results/<experiment>/
        LATEST                      version id of the most recent run
        <version_id>/
            config.json
            manifest.json           code/data/prompt/tool/env versions
            code.diff               only if the working tree was dirty
            agent_responses_r<N>.csv

Rerunning an identical setup reuses (and overwrites) the same version folder.
"""

import json
from pathlib import Path

from src.paths import RESULTS_FOLDER
from src.versioning import build_manifest

LATEST_FILE = "LATEST"


def responses_filename(repeat: int) -> str:
    """CSV name for one repeat (1-indexed)."""
    return f"agent_responses_r{repeat}.csv"


def results_dir(experiment: str, version_id: str | None = None) -> Path:
    """Folder holding one version's results; defaults to the latest version."""
    experiment_dir = RESULTS_FOLDER / experiment
    if version_id is None:
        latest = experiment_dir / LATEST_FILE
        version_id = latest.read_text(encoding="utf-8").strip()
    return experiment_dir / version_id


def save_config(config) -> Path:
    """Create the version folder, write the setup into it, and return its path.

    Writes config.json, manifest.json and, if the working tree has uncommitted
    Python changes, code.diff. Also points results/<experiment>/LATEST at it.
    """
    manifest, diff = build_manifest(config)
    version_id = manifest["version_id"]
    path = RESULTS_FOLDER / config.name / version_id
    if path.is_dir():
        print(f"Version {version_id} already exists; overwriting its results.")
    path.mkdir(parents=True, exist_ok=True)

    (path / "config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    diff_path = path / "code.diff"
    if diff:
        diff_path.write_text(diff, encoding="utf-8")
    else:
        diff_path.unlink(missing_ok=True)
    (path.parent / LATEST_FILE).write_text(version_id + "\n", encoding="utf-8")

    code = manifest["code"]
    print(
        f"Version {version_id} (commit {str(code['commit'])[:8]}"
        f"{', dirty' if code['dirty'] else ''}) -> {path}"
    )
    return path


def save_results(path: Path, responses, repeat: int):
    output_file = path / responses_filename(repeat)
    responses.to_csv(output_file, index=False)

    failures = responses["raw_output_decision"].isna().sum()
    print(f"\nRepeat {repeat}: processed {len(responses)} cases ({failures} failed).")
    print(f"Saved to {output_file}")

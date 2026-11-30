"""Versioning manifest written next to each experiment's results.

Captures everything that can change an agent's behaviour between runs:
- code: git commit, dirty flag, and a hash of uncommitted changes (the diff
  itself is saved as code.diff so a dirty run stays reproducible)
- data: content hash of the case file
- prompts: hash of the rendered prompt templates (both rubric variants)
- tools: hash of what the LLM sees per tool (name, description, args schema)
- environment: Python and key package versions

`version_id` combines all component hashes plus the config, so two runs with
the same id were produced under identical conditions.
"""

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

from src.dataset_descriptions import DATASET_METADATA
from src.paths import DATA_FOLDER, ROOT_FOLDER
from src.prompts import (
    AGENT_BACKSTORY,
    AGENT_GOAL,
    AGENT_ROLE,
    FAIRNESS_POLICIES,
    TASK_DESCRIPTION,
    _FEEDBACK_GUIDANCE,
    expected_output,
    self_assessment_rubric,
)
from src.tools import FEEDBACK_TOOLS, TOOL_GROUPS

PACKAGES = ["crewai", "pydantic", "pandas"]


def _sha(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()[:12]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT_FOLDER, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def code_version() -> tuple[dict, str]:
    """Git state and the uncommitted diff (empty if clean).

    The diff covers modified tracked .py files plus the full content of
    untracked .py files, which `git diff` alone would miss.
    """
    commit = (_git("rev-parse", "HEAD") or "").strip() or None
    diff = _git("diff", "HEAD", "--", "*.py") or ""
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "*.py") or ""
    for rel in sorted(untracked.split()):
        content = (ROOT_FOLDER / rel).read_text(encoding="utf-8", errors="replace")
        diff += f"\n=== untracked: {rel} ===\n{content}"
    return {
        "commit": commit,
        "dirty": bool(diff),
        "diff_hash": _sha(diff) if diff else None,
    }, diff


def data_version(dataset_name: str, model_id: str) -> dict:
    path = DATA_FOLDER / dataset_name / f"results_{model_id}.jsonl"
    return {
        "path": str(path.relative_to(ROOT_FOLDER)),
        "hash": _sha(path.read_bytes()),
    }


def prompt_version(dataset_name: str) -> dict:
    """Hash rendered templates, so comment-only edits don't change the version."""
    parts = {
        "role": AGENT_ROLE,
        "goal": AGENT_GOAL,
        "backstory": AGENT_BACKSTORY,
        "task": TASK_DESCRIPTION,
        "rubric_with_utility": self_assessment_rubric(True),
        "rubric_without_utility": self_assessment_rubric(False),
        "output_with_utility": expected_output(True),
        "output_without_utility": expected_output(False),
        "fairness_policies": json.dumps(FAIRNESS_POLICIES, sort_keys=True),
        "feedback_guidance": json.dumps(_FEEDBACK_GUIDANCE, sort_keys=True),
        "domain_context": json.dumps(
            DATASET_METADATA.get(dataset_name), sort_keys=True
        ),
    }
    return {
        "hash": _sha(json.dumps(parts, sort_keys=True)),
        "parts": {k: _sha(v) for k, v in parts.items()},
    }


def tool_version() -> dict:
    """Per-tool hash of the LLM-facing interface."""
    tools = {}
    for group, group_tools in {**TOOL_GROUPS, "feedback": FEEDBACK_TOOLS}.items():
        for t in group_tools:
            schema = t.args_schema.model_json_schema() if t.args_schema else {}
            tools[t.name] = {
                "group": group,
                "hash": _sha(t.description + json.dumps(schema, sort_keys=True)),
            }
    return {
        "hash": _sha(json.dumps(tools, sort_keys=True)),
        "tools": tools,
    }


def environment_version() -> dict:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "packages": packages,
    }


def build_manifest(config) -> tuple[dict, str]:
    """Return (manifest, uncommitted diff)."""
    code, diff = code_version()
    manifest = {
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "command": " ".join(sys.argv),
        "code": code,
        "data": data_version(config.dataset.name, config.model_id),
        "prompts": prompt_version(config.dataset.name),
        "tools": tool_version(),
        "environment": environment_version(),
    }
    components = {
        "config": config.model_dump_json(),
        "code": f"{code['commit']}:{code['diff_hash']}",
        "data": manifest["data"]["hash"],
        "prompts": manifest["prompts"]["hash"],
        "tools": manifest["tools"]["hash"],
        "environment": json.dumps(manifest["environment"], sort_keys=True),
    }
    manifest["version_id"] = _sha(json.dumps(components, sort_keys=True))
    return manifest, diff

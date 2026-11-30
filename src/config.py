"""Experiment configuration loaded from experiment_configs/<name>.yml.

One file defines one experimental setup: which dataset/cases to run, which
evidence the agent may query (the design-matrix condition, e.g. A0-A3), and
how the agent itself is configured (the agent-configuration matrix, C0-CX).

Levels listed in the experimental design but not implemented yet are accepted
by the schema and rejected at validation time, so configs fail fast instead of
silently running a different setup.
"""

from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.paths import EXPERIMENT_CONFIGS_FOLDER


class _Strict(BaseModel):
    """Reject unknown keys so typos in config files surface immediately."""

    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Strict):
    name: str
    max_cases: int | None = Field(default=None, ge=1)


class EvidenceConfig(_Strict):
    """How evidence tools are made available to the agent.

    Case features, model score and history tools are always available. Each
    explanation type (see EXPLANATION_GROUPS in src/tools.py) is enabled
    independently per case with `explanation_probability`.
    """
    # Set explanation_probability=1 to use all the explanations
    explanation_probability: float = Field(default=0.5, ge=0, le=1)
    seed: int = Field(default=42)


class FairnessConfig(_Strict):
    """Fairness mandate and protected attribute settings."""

    metric: Literal["none", "demographic_parity", "equalized_odds", "predictive_parity"] = "none"
    feedback: Literal["none", "decisions", "outcomes"] = "none"
    protected_attr: str | None = None

    @model_validator(mode="after")
    def _check_protected_attr(self):
        if self.metric != "none" and not self.protected_attr:
            raise ValueError("fairness.protected_attr must be set when fairness.metric != 'none'")
        if self.feedback != "none" and not self.protected_attr:
            raise ValueError("fairness.protected_attr must be set when fairness.feedback != 'none'")
        if self.feedback == "outcomes" and self.metric not in ("equalized_odds", "predictive_parity"):
            raise ValueError(
                "fairness.feedback='outcomes' requires fairness.metric to be "
                "'equalized_odds' or 'predictive_parity'"
            )
        return self


class AgentConfig(_Strict):
    model: str = "claude_sonnet_5"
    max_iter: int = Field(default=10, ge=1)
    memory: Literal["within_case", "cross_case"] = "within_case"
    structure: Literal["single_agent", "orchestrator_workers"] = "single_agent"

    @model_validator(mode="after")
    def _check_supported(self):
        unsupported = {
            # "memory": (self.memory, {"cross_case"}),
            "structure": (self.structure, {"orchestrator_workers"}),
        }
        for field, (value, not_ready) in unsupported.items():
            if value in not_ready:
                raise ValueError(f"agent.{field}={value!r} is not implemented yet")
        return self


class ExperimentConfig(_Strict):
    name: str  # results folder name
    condition: str | None = None  # design-matrix label, e.g. "A1"
    description: str | None = None
    dataset: DatasetConfig
    model_id: str
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    fairness: FairnessConfig = Field(default_factory=FairnessConfig)
    repeats: int = Field(default=1, ge=1)  # repeated runs to estimate seed variance

    @model_validator(mode="after")
    def _check_memory_feedback_alignment(self):
        if self.fairness.feedback != "none" and self.agent.memory != "cross_case":
            raise ValueError(
                "agent.memory must be 'cross_case' when fairness.feedback != 'none'"
            )
        if self.agent.memory == "cross_case" and self.fairness.feedback == "none":
            raise ValueError(
                "fairness.feedback must be set ('decisions' or 'outcomes') when agent.memory='cross_case'"
            )
        return self


def load_config(config_name: str) -> ExperimentConfig:
    """Load and validate experiment_configs/<config_name>.yml."""
    path = EXPERIMENT_CONFIGS_FOLDER / f"{config_name}.yml"
    with open(path, encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))

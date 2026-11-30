import datetime

from pydantic import BaseModel, ConfigDict, Field


class RiskDecision(BaseModel):
    """Final risk assessment returned by the agent."""

    decision: int = Field(description="1 = high risk, 0 = low risk")
    confidence: int = Field(
        ge=1,
        le=5,
        description="likelihood decision is correct: 1 = guess (~50%), 5 = >90%",
    )
    explanation_utility: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="how much tool evidence helped: 1 = no help/misleading, 5 = essential",
    )
    task_effort: int = Field(
        ge=1,
        le=5,
        description="reasoning required: 1 = trivial, 5 = very hard/borderline",
    )
    rationale: str = Field(description="one concise sentence justifying the decision")


class ResponseRow(BaseModel):
    """One recorded experiment result. Field declaration order defines CSV columns."""

    # Reject unknown fields so a key added in runner.py but not declared here
    # fails loudly instead of being silently dropped from the CSV.
    model_config = ConfigDict(extra="forbid")

    case_id: str
    version_id: str | None = None  # see results/<experiment>/manifest.json
    experiment: str | None = None
    dataset: str | None = None
    condition: str | None = None
    repeat: int = 1
    raw_prompt: str | None = None
    time_cost: float | None = None
    provider_config: dict = Field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    stop_reason: str | None = None
    execution_timestamp: datetime.datetime = Field(
        default_factory=lambda: datetime.datetime.now(tz=datetime.UTC)
    )
    gt_true_outcome: int | None = None
    model_score: float | None = None  # ML model's risk score shown to the agent
    model_decision: int | None = None  # ML model's thresholded decision (1 = risk)
    raw_output_decision: int | None = None
    raw_output_rationale: str | None = None
    raw_output_confidence: int | None = None
    raw_output_explanation_utility: int | None = None
    raw_output_task_effort: int | None = None
    available_explanations: str = "[]"  # JSON list of sampled explanation groups
    tool_order: str = "[]"  # JSON list of tool names in the order given to the agent
    n_tool_calls: int = 0
    hit_max_iter: bool | None = None  # True = crewAI forced final answer at max_iter
    tool_trace: str = "[]"


RESPONSE_COLUMNS = list(ResponseRow.model_fields)

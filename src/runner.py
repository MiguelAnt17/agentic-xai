"""Per-case agent execution and the experiment case loop."""

import json
import logging
import random
import time

from src.agent import build_agent, build_crew, build_task
from src.config import ExperimentConfig
from src.gateway_llm import LLMGatewayClient
from src.group_feedback import GroupFeedbackMemory
from src.schemas import ResponseRow
from src.tools import (
    sample_explanations,
    select_tools,
    set_current_case,
    set_current_feedback,
)
from src.trace import ToolTrace, set_current_trace

logger = logging.getLogger(__name__)

def provider_config(config: ExperimentConfig) -> dict:
    """Run configuration recorded on every response row."""
    return {
        **config.agent.model_dump(),
        "evidence": config.evidence.model_dump(),
        "framework": "crewai",
        "tool_calling": "native",
        "provider_id": "FeedzaiGateway-CrewAI-Agentic",
    }

def create_llm(config: ExperimentConfig) -> LLMGatewayClient:
    """Build the shared gateway client, failing fast on bad credentials."""
    llm = LLMGatewayClient(model=config.agent.model)
    llm._get_access_token()
    return llm

def _hit_max_iter(agent) -> bool | None:
    """True if crewAI forced the final answer because max_iter was reached."""
    executor = agent.agent_executor
    return executor.iterations >= agent.max_iter

def _row_metadata(config: ExperimentConfig, repeat: int, version_id: str) -> dict:
    """Fields shared by every row of one repeat."""
    return {
        "version_id": version_id,
        "experiment": config.name,
        "dataset": config.dataset.name,
        "condition": config.condition,
        "repeat": repeat,
        "provider_config": provider_config(config),
    }

def build_row(
    case: dict,
    config: ExperimentConfig,
    llm: LLMGatewayClient,
    metadata: dict,
    explanations: list[str],
    tools: list,
) -> ResponseRow:
    """Run agent for one case and return one response row."""
    set_current_case(case)
    trace = ToolTrace()
    set_current_trace(trace)

    case_features = {
        case["feature_names"][i]: case["feature_values"][i]
        for i in range(len(case["feature_names"]))
    }

    analyst = build_agent(llm, config.agent, tools, config.dataset.name)
    task = build_task(
        analyst,
        case_features,
        case["model_score"],
        has_explanations=bool(explanations),
        fairness_metric=config.fairness.metric,
        protected_attr=config.fairness.protected_attr,
        feedback=config.fairness.feedback,
    )
    crew = build_crew(analyst, task)

    usage_before = llm.get_token_usage_summary()

    started = time.time()
    result = crew.kickoff()
    processing_time = time.time() - started

    decision = result.pydantic
    hit_max_iter = _hit_max_iter(analyst)
    usage_after = llm.get_token_usage_summary()
    prompt_tokens = usage_after.prompt_tokens - usage_before.prompt_tokens
    completion_tokens = usage_after.completion_tokens - usage_before.completion_tokens

    return ResponseRow(
        case_id=str(case["case_id"]),
        **metadata,
        raw_prompt=f"{analyst.role}\n\n{analyst.backstory}\n\n{analyst.goal}\n\n{task.description}\n\n{task.expected_output}",
        raw_output_decision=decision.decision if decision else None,
        raw_output_rationale=decision.rationale if decision else None,
        raw_output_confidence=decision.confidence if decision else None,
        raw_output_explanation_utility=(
            decision.explanation_utility if decision and explanations else None
        ),
        raw_output_task_effort=decision.task_effort if decision else None,
        time_cost=processing_time,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stop_reason="decision" if decision else "no_structured_output",
        gt_true_outcome=case["label"],
        model_score=case["model_score"],
        model_decision=case["model_decision"],
        available_explanations=json.dumps(explanations),
        tool_order=json.dumps([t.name for t in tools]),
        n_tool_calls=len(trace),
        hit_max_iter=hit_max_iter,
        tool_trace=trace.as_json(),
    )

def _error_row(
    case: dict,
    metadata: dict,
    explanations: list[str],
    tools: list,
    err: Exception,
) -> ResponseRow:
    """Placeholder row so one failed case does not lose the whole run."""
    return ResponseRow(
        case_id=str(case["case_id"]),
        **metadata,
        stop_reason=f"error: {type(err).__name__}",
        gt_true_outcome=case["label"],
        model_score=case["model_score"],
        model_decision=case["model_decision"],
        available_explanations=json.dumps(explanations),
        tool_order=json.dumps([t.name for t in tools]),
    )

def run_cases(
    cases: list,
    config: ExperimentConfig,
    llm: LLMGatewayClient,
    repeat: int,
    version_id: str,
) -> list[dict]:
    """Run every case once (one repeat) and return rows ready for a DataFrame."""
    metadata = _row_metadata(config, repeat, version_id)
    evidence = config.evidence
    feedback = config.fairness.feedback
    memory = (
        GroupFeedbackMemory(
            protected_attr=config.fairness.protected_attr,
            fairness_metric=config.fairness.metric,
            feedback=feedback,
        )
        if feedback != "none"
        else None
    )
    set_current_feedback(memory)
    rng = random.Random(f"{evidence.seed}-{repeat}")
    rows = []
    for case in cases:
        explanations = sample_explanations(rng, evidence.explanation_probability)
        tools = select_tools(explanations, feedback=feedback)
        rng.shuffle(tools)
        try:
            row = build_row(case, config, llm, metadata, explanations, tools)
        except Exception as err:
            logger.exception("Case %s failed", case["case_id"])
            print(f"--- Case #{case['case_id']} FAILED: {type(err).__name__}: {err}")
            row = _error_row(case, metadata, explanations, tools, err)
        else:
            if memory is not None:
                memory.record(case, row)
            print(f"--- Case #{case['case_id']} ---")
            print(f"    explanations: {explanations or '-'}")
            print(
                f"    tool calls:  {row.n_tool_calls}  stop: {row.stop_reason}"
                f"  hit_max_iter: {row.hit_max_iter}"
            )
            print(f"    decision:    {row.raw_output_decision}")
            print(f"    true outcome:{row.gt_true_outcome}")
        rows.append(row.model_dump())

    return rows

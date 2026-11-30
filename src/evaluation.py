"""Evaluate agentic experiment results (agent_responses_r<N>.csv).

Metrics per repeat:
- decision accuracy vs the true outcome
- ML model (B0) accuracy, agent-model agreement, and override outcomes:
  rescue (model wrong, agent right) and harm (model right, agent wrong)
- % of cases in which each tool was called at least once
- distribution of self-reported ratings (confidence, utility, effort)
- calibration of each rating against accuracy (accuracy per rating level)

Cases where the agent produced no decision are counted as failures and
excluded from every metric.
"""

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.tools import FEEDBACK_TOOLS, TOOL_GROUPS, select_tools

RATINGS = {
    "confidence": "raw_output_confidence",
    "explanation_utility": "raw_output_explanation_utility",
    "task_effort": "raw_output_task_effort",
}
RATING_LEVELS = range(1, 6)


def load_experiment_results(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one repeat's CSV and return (parsed results, failed rows)."""
    results = pd.read_csv(path)

    # Only a missing decision is a failure; other columns (e.g.
    # explanation_utility when no explanation was available) may be empty.
    failed = results["raw_output_decision"].isna()
    failures = results.loc[failed]
    results = results.loc[~failed]

    return parse_results(results), failures


ALL_TOOLS = [tool.name for tools in TOOL_GROUPS.values() for tool in tools] + [
    tool.name for tool in FEEDBACK_TOOLS
]


def _tool_calls(raw: Any) -> list[str]:
    """Tool names (one per call, in call order) from the tool_trace JSON string."""
    return [s["tool"] for s in json.loads(raw)]


def _available_tools(raw: Any) -> set[str]:
    """Tool names available in a case, from the available_explanations JSON list."""
    groups = json.loads(raw) if isinstance(raw, str) and raw.strip() else []
    return {tool.name for tool in select_tools(groups)}


def parse_results(results: pd.DataFrame) -> pd.DataFrame:
    """Add normalized decision, outcome, rating, and tool columns."""

    parsed = results.copy()
    # provider_config is stored as a Python dict repr; parse it row by row.
    parsed["llm_model"] = parsed["provider_config"].apply(
        lambda raw: ast.literal_eval(raw).get("model")
    )
    parsed["llm_decision"] = pd.to_numeric(
        parsed["raw_output_decision"], errors="coerce"
    ).astype("Int64")
    parsed["true_outcome"] = pd.to_numeric(
        parsed["gt_true_outcome"], errors="coerce"
    ).astype("Int64")
    parsed["model_decision"] = pd.to_numeric(
        parsed["model_decision"], errors="coerce"
    ).astype("Int64")
    # B0 reference: was the ML model right, and did the agent deviate from it.
    # Within a model_correct stratum, override and correct are the same event
    # (model wrong: override = rescue; model right: override = harm).
    parsed["model_correct"] = (
        parsed["model_decision"] == parsed["true_outcome"]
    ).astype(bool)
    parsed["override"] = (parsed["llm_decision"] != parsed["model_decision"]).astype(
        bool
    )
    for name, column in RATINGS.items():
        parsed[name] = pd.to_numeric(parsed[column], errors="coerce").astype("Int64")

    trace = parsed["tool_trace"]
    # One available_<tool> column per registered tool: 1 if the tool was given
    # to the agent in this case, 0 if not. Prefer tool_order (records exact tools
    # including feedback tools); fall back to available_explanations if absent.
    if "tool_order" in parsed.columns and parsed["tool_order"].notna().all():
        available = parsed["tool_order"].apply(
            lambda raw: set(json.loads(raw)) if isinstance(raw, str) and raw.strip() else set()
        )
    else:
        available = parsed["available_explanations"].apply(_available_tools)
    for tool in ALL_TOOLS:
        parsed[f"available_{tool}"] = available.apply(
            lambda names, t=tool: int(t in names)
        )

    calls = trace.apply(_tool_calls)
    # One column per registered tool with its call count in this case
    # (0 if unavailable in this experiment or never called).
    for tool in ALL_TOOLS:
        parsed[tool] = calls.apply(lambda names, t=tool: names.count(t)).astype(int)
    parsed["correct"] = (parsed["llm_decision"] == parsed["true_outcome"]).astype(bool)

    return parsed


def _tool_usage(df: pd.DataFrame) -> dict[str, float]:
    """Share of cases in which each tool was called at least once."""
    return {tool: float((df[tool] > 0).mean()) for tool in ALL_TOOLS}


def _override_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Model correctness, agreement, and rescue/harm rates against B0.

    Rescue: model wrong and agent right (an override on a model error).
    Harm: model right and agent wrong (an override on a correct decision).
    Rates are None when their stratum is empty.
    """
    wrong = df[~df["model_correct"]]
    right = df[df["model_correct"]]
    rescued = int(wrong["correct"].sum())
    harmed = int((~right["correct"]).sum())
    return {
        "model_accuracy": float(df["model_correct"].mean()),
        "agreement": float((~df["override"]).mean()),
        "rescue": {
            "model_wrong": len(wrong),
            "rescued": rescued,
            "rate": rescued / len(wrong) if len(wrong) else None,
        },
        "harm": {
            "model_right": len(right),
            "harmed": harmed,
            "rate": harmed / len(right) if len(right) else None,
        },
    }


def _rating_metrics(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Distribution of one rating plus its calibration against accuracy."""
    # Rows without this rating (not asked or not returned) are excluded.
    rated = df[name].notna()
    result: dict[str, Any] = {"n": int(rated.sum())}
    if not rated.any():
        return result

    values = df.loc[rated, name].astype(int)
    correct = df.loc[rated, "correct"].astype(bool)
    result["mean"] = float(values.mean())
    result["distribution"] = {
        str(level): float((values == level).mean()) for level in RATING_LEVELS
    }
    # Calibration: accuracy at each rating level that occurred.
    result["accuracy_by_level"] = {
        str(level): {"n": int(mask.sum()), "accuracy": float(correct[mask].mean())}
        for level in RATING_LEVELS
        if (mask := values == level).any()
    }

    return result


def evaluate_results(results: pd.DataFrame, failures: pd.DataFrame) -> dict[str, Any]:
    """Compute accuracy, tool usage, and rating metrics."""
    metrics: dict[str, Any] = {
        "total_cases": len(results) + len(failures),
        "rows_evaluated": len(results),
        "rows_failed": len(failures),
    }
    if not failures.empty:
        metrics["failures_by_stop_reason"] = (
            failures["stop_reason"].value_counts().to_dict()
        )
    if results.empty:
        return metrics

    metrics["accuracy"] = float(results["correct"].mean())
    metrics.update(_override_metrics(results))
    metrics["mean_tool_calls"] = float(results["n_tool_calls"].mean())

    metrics["tool_usage"] = _tool_usage(results)
    metrics["ratings"] = {name: _rating_metrics(results, name) for name in RATINGS}

    return metrics


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value: float | None) -> str:
    return f"{value:.3f}"


def _rating_lines(name: str, r: dict[str, Any]) -> list[str]:
    if "mean" not in r:
        return [f"  {name}: no ratings"]
    dist = "  ".join(f"{k}:{_pct(v)}" for k, v in r["distribution"].items())
    lines = [
        f"  {name} (n={r['n']}, mean={r['mean']:.2f})",
        f"    distribution  {dist}",
    ]
    by_level = "  ".join(
        f"{k}:{_pct(v['accuracy'])} (n={v['n']})"
        for k, v in r["accuracy_by_level"].items()
    )
    lines.append(f"    accuracy by level  {by_level}")
    return lines


def format_report(metrics: dict[str, Any]) -> str:
    """Render one repeat's metrics as compact terminal text."""
    lines = [
        (
            f"Rows: {metrics['rows_evaluated']}/{metrics['total_cases']} evaluated "
            f"({metrics['rows_failed']} failed)"
        )
    ]
    for reason, count in metrics.get("failures_by_stop_reason", {}).items():
        lines.append(f"  failed - {reason}: {count}")
    if "accuracy" not in metrics:
        return "\n".join(lines)

    lines.append(f"\nDecision accuracy: {_pct(metrics['accuracy'])}")
    lines.append(f"Model (B0) accuracy: {_pct(metrics['model_accuracy'])}")
    lines.append(f"Agreement with model: {_pct(metrics['agreement'])}")
    rescue, harm = metrics["rescue"], metrics["harm"]
    lines.append(
        f"  rescue (model wrong -> agent right): {rescue['rescued']}/"
        f"{rescue['model_wrong']} ({_pct(rescue['rate'])})"
    )
    lines.append(
        f"  harm (model right -> agent wrong): {harm['harmed']}/"
        f"{harm['model_right']} ({_pct(harm['rate'])})"
    )
    lines.append(
        f"\nTool usage (% of cases, mean calls/case {_num(metrics['mean_tool_calls'])})"
    )
    for tool, share in sorted(metrics["tool_usage"].items(), key=lambda x: -x[1]):
        lines.append(f"  {tool}: {_pct(share)}")
    lines.append("\nRatings")
    for name, r in metrics["ratings"].items():
        lines.extend(_rating_lines(name, r))
    return "\n".join(lines)

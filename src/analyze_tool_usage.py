"""Analyze tool usage patterns across experiments E0, E1, E2."""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def analyze_tool_usage(csv_path: str, experiment_name: str) -> dict:
    """Analyze tool usage patterns from one experiment's results CSV."""
    df = pd.read_csv(csv_path)

    # Overall tool call counts
    all_tools = []
    for trace_str in df["tool_trace"]:
        trace = json.loads(trace_str)
        all_tools.extend([s["tool"] for s in trace])
    total_calls = Counter(all_tools)

    # Per-case patterns
    tool_calls_per_case = []
    cases_using_tool = defaultdict(int)
    tool_positions = defaultdict(list)  # relative position (0=first, 1=last)

    for _, row in df.iterrows():
        trace = json.loads(row["tool_trace"])
        tools_in_case = [s["tool"] for s in trace]
        n_calls = len(tools_in_case)
        tool_calls_per_case.append(n_calls)

        # Mark which tools were used in this case
        used_in_case = set(tools_in_case)
        for tool in used_in_case:
            cases_using_tool[tool] += 1

        # Track relative position for each tool call
        for i, tool in enumerate(tools_in_case):
            if n_calls > 1:
                tool_positions[tool].append(i / (n_calls - 1))
            else:
                tool_positions[tool].append(0.0)

    # Compile results
    return {
        "experiment": experiment_name,
        "total_cases": len(df),
        "tool_calls_per_case": {
            "mean": statistics.mean(tool_calls_per_case),
            "median": statistics.median(tool_calls_per_case),
            "min": min(tool_calls_per_case),
            "max": max(tool_calls_per_case),
        },
        "tool_usage": {
            tool: {
                "total_calls": total_calls[tool],
                "cases_used": cases_using_tool[tool],
                "usage_rate": cases_using_tool[tool] / len(df),
                "calls_per_case_when_used": total_calls[tool] / cases_using_tool[tool]
                if cases_using_tool[tool] > 0
                else 0,
                "avg_position": (
                    statistics.mean(tool_positions[tool])
                    if tool_positions[tool]
                    else None
                ),
            }
            for tool in sorted(total_calls.keys())
        },
    }


def compare_experiments(results: list[dict]) -> None:
    """Print a comparison table of tool usage across experiments."""
    all_tools = sorted(
        set().union(*[r["tool_usage"].keys() for r in results]),
        key=lambda t: sum(r["tool_usage"].get(t, {}).get("total_calls", 0) for r in results),
        reverse=True,
    )

    # Header
    print("\n" + "=" * 120)
    print(f"{'Tool':<35} | {'E0 (No Fairness)':<25} | {'E1 (Fairness Mandate)':<25} | {'E2 (Fairness + Tool)':<25}")
    print("=" * 120)

    for tool in all_tools:
        # Highlight the fairness tool
        is_fairness_tool = "fairness" in tool
        marker = ">>> " if is_fairness_tool else "    "

        row = f"{marker}{tool:<31}"
        for r in results:
            usage = r["tool_usage"].get(tool)
            if usage:
                row += f" | {usage['usage_rate']:>5.0%} ({usage['total_calls']:>3} calls)"
            else:
                row += f" | {'—':>5}  {'—':>10}"
        print(row)

    # Summary stats
    print("=" * 120)
    print(f"{'Calls per case (mean)':<35}", end="")
    for r in results:
        print(f" | {r['tool_calls_per_case']['mean']:>19.2f}", end="")
    print()

    print(f"{'Calls per case (median)':<35}", end="")
    for r in results:
        print(f" | {r['tool_calls_per_case']['median']:>19.0f}", end="")
    print()
    print("=" * 120)


def analyze_fairness_tool_detail(csv_path: str, experiment_name: str) -> None:
    """Deep-dive analysis of get_cross_case_fairness_stats usage."""
    df = pd.read_csv(csv_path)
    tool_name = "get_cross_case_fairness_stats"

    positions = []
    never_called = 0
    call_counts = Counter()
    decisions_by_fairness_call = {"called": [], "not_called": []}

    for _, row in df.iterrows():
        trace = json.loads(row["tool_trace"])
        tools_in_case = [s["tool"] for s in trace]
        n = len(tools_in_case)
        fairness_positions = [
            i for i, t in enumerate(tools_in_case) if t == tool_name
        ]

        if not fairness_positions:
            never_called += 1
            decisions_by_fairness_call["not_called"].append(
                row["raw_output_decision"]
            )
        else:
            for pos in fairness_positions:
                positions.append(pos / (n - 1) if n > 1 else 0.0)
            decisions_by_fairness_call["called"].append(row["raw_output_decision"])

        call_counts[len(fairness_positions)] += 1

    print(f"\n{experiment_name}: Detailed analysis of {tool_name}")
    print("-" * 80)
    print(f"Total cases: {len(df)}")
    print(f"Cases calling the tool: {len(df) - never_called} ({(len(df) - never_called) / len(df):.0%})")
    print(f"Cases NOT calling the tool: {never_called}")
    print()

    if positions:
        print("Position in call sequence (0=first, 1=last):")
        print(f"  Mean:   {statistics.mean(positions):.2f}")
        print(f"  Median: {statistics.median(positions):.2f}")
        print()

    # Decision bias check: does the tool influence decisions?
    called_decisions = pd.Series(decisions_by_fairness_call["called"])
    not_called_decisions = pd.Series(decisions_by_fairness_call["not_called"])

    if len(called_decisions) > 0:
        print("Decision patterns:")
        print(f"  When fairness tool called:     Positive rate = {called_decisions.mean():.1%}")
    if len(not_called_decisions) > 0:
        print(f"  When fairness tool NOT called: Positive rate = {not_called_decisions.mean():.1%}")


if __name__ == "__main__":
    base_path = Path(__file__).parent.parent / "results"

    experiments = [
        (
            "E0 (No Fairness)",
            base_path
            / "Adult_E0_deepseek"
            / "6229de3cb417"
            / "agent_responses_r1.csv",
        ),
        (
            "E1 (Fairness Mandate)",
            base_path
            / "Adult_E1_deepseek_Demographic_Parity"
            / "8e1fa14d53f3"
            / "agent_responses_r1.csv",
        ),
        (
            "E2 (Fairness + Tool)",
            base_path
            / "Adult_E2_deepseek_Demographic_Parity"
            / "92df913fa867"
            / "agent_responses_r1.csv",
        ),
    ]

    results = []
    for name, path in experiments:
        results.append(analyze_tool_usage(str(path), name))

    compare_experiments(results)

    # Deep-dive on E2's fairness tool
    analyze_fairness_tool_detail(str(experiments[2][1]), "E2")

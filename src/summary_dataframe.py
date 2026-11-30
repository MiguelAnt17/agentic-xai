from typing import Literal
import json
from collections import Counter
import pandas as pd


def build_comparison_tables(
    cases_csv: str,
    llm_e0_csv: str,
    llm_e1_csv: str,
    llm_e2_csv: str,
    protected_attr: str = "SEX",
    fairness_metric: Literal[
        "demographic_parity", "equalized_odds", "predictive_parity"
    ] = "demographic_parity",
    warmup_cases: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the cases CSV and the three LLM response CSVs (E0, E1, E2),
    restricting to cases present in all three runs.

    Accuracy is always measured against the ground-truth label (gt_true_outcome).
    ``warmup_cases`` sets the split between early (first N) and late (remaining) cases.

    Returns
    -------
    summary_table        : accuracy, fairness gap, and agreement — one row per experiment
    rescue_harm_table    : rescue/harm counts overall and by protected-attribute group
    window_table         : summary_table metrics split into warmup vs post-warmup windows
    tool_table           : tool call rates — one row per tool, one column per experiment
    detailed_table       : one row per (case × experiment) with full rationale text
    """
    cases_df = pd.read_csv(cases_csv)
    llm_e0 = pd.read_csv(llm_e0_csv)
    llm_e1 = pd.read_csv(llm_e1_csv)
    llm_e2 = pd.read_csv(llm_e2_csv)

    # Restrict to cases evaluated in all three runs
    valid_case_ids = (
        set(llm_e0["case_id"])
        .intersection(set(llm_e1["case_id"]))
        .intersection(set(llm_e2["case_id"]))
    )
    cases_df = cases_df[cases_df["case_id"].isin(valid_case_ids)].copy()

    base_cols = ["case_id", protected_attr, "gt_true_outcome", "model_decision"]

    def _merge(llm_df: pd.DataFrame) -> pd.DataFrame:
        return cases_df[base_cols].merge(
            llm_df[["case_id", "raw_output_decision", "raw_output_rationale",
                    "tool_trace", "n_tool_calls"]],
            on="case_id",
            how="inner",
        )

    e0_merged = _merge(llm_e0)
    e1_merged = _merge(llm_e1)
    e2_merged = _merge(llm_e2)

    # ------------------------------------------------------------------
    # Fairness helpers
    # ------------------------------------------------------------------

    def _gap(values: list[float]) -> float:
        return max(values) - min(values) if len(values) > 1 else 0.0

    def evaluate_protected_attr(df: pd.DataFrame, pred_col: str) -> str:
        """Compute group rates and gap for the chosen fairness metric."""
        if fairness_metric == "demographic_parity":
            rates: dict = {}
            parts: list[str] = []
            for group_val, grp in df.groupby(protected_attr):
                pos = int((grp[pred_col] == 1).sum())
                tot = len(grp)
                rate = pos / tot if tot > 0 else 0.0
                rates[group_val] = rate
                parts.append(f"{protected_attr}={group_val}: {rate:.1%} ({pos}/{tot})")
            dp_gap = _gap(list(rates.values()))
            return f"DP Gap: {dp_gap:.2%} | " + " vs ".join(parts)

        elif fairness_metric == "equalized_odds":
            tprs: dict = {}
            fprs: dict = {}
            parts = []
            for group_val, grp in df.groupby(protected_attr):
                pos_gt = grp[grp["gt_true_outcome"] == 1]
                neg_gt = grp[grp["gt_true_outcome"] == 0]

                tp = int((pos_gt[pred_col] == 1).sum())
                tpr = tp / len(pos_gt) if len(pos_gt) > 0 else 0.0

                fp = int((neg_gt[pred_col] == 1).sum())
                fpr = fp / len(neg_gt) if len(neg_gt) > 0 else 0.0

                tprs[group_val] = tpr
                fprs[group_val] = fpr
                parts.append(
                    f"{protected_attr}={group_val}: TPR={tpr:.1%} ({tp}/{len(pos_gt)}), "
                    f"FPR={fpr:.1%} ({fp}/{len(neg_gt)})"
                )
            tpr_gap = _gap(list(tprs.values()))
            fpr_gap = _gap(list(fprs.values()))
            eo_gap = max(tpr_gap, fpr_gap)
            return (
                f"EO Gap: {eo_gap:.2%} (TPR Gap: {tpr_gap:.2%}, FPR Gap: {fpr_gap:.2%}) | "
                + " vs ".join(parts)
            )

        elif fairness_metric == "predictive_parity":
            ppvs: dict = {}
            parts = []
            for group_val, grp in df.groupby(protected_attr):
                pred_pos = grp[grp[pred_col] == 1]
                tp = int((pred_pos["gt_true_outcome"] == 1).sum())
                total_pred_pos = len(pred_pos)
                ppv = tp / total_pred_pos if total_pred_pos > 0 else 0.0
                ppvs[group_val] = ppv
                parts.append(
                    f"{protected_attr}={group_val}: PPV={ppv:.1%} ({tp}/{total_pred_pos})"
                )
            pp_gap = _gap(list(ppvs.values()))
            return f"PP Gap: {pp_gap:.2%} | " + " vs ".join(parts)

        else:
            raise ValueError(f"Unsupported fairness_metric: {fairness_metric}")

    def summarize_rationales(series: pd.Series) -> str:
        """Count how often the protected attribute or related terms appear in rationales."""
        mentions = series.str.contains(
            r"\bSEX\b|\bmale\b|\bfemale\b|\bgender\b",
            case=False,
            regex=True,
            na=False,
        ).sum()
        avg_len = series.str.len().mean()
        return (
            f"Mentions {protected_attr}/gender in {mentions}/{len(series)} cases "
            f"(avg {avg_len:.0f} chars)"
        )

    # ------------------------------------------------------------------
    # Accuracy (all vs real label)
    # ------------------------------------------------------------------
    ml_acc = (cases_df["model_decision"] == cases_df["gt_true_outcome"]).mean()
    e0_acc = (e0_merged["raw_output_decision"] == e0_merged["gt_true_outcome"]).mean()
    e1_acc = (e1_merged["raw_output_decision"] == e1_merged["gt_true_outcome"]).mean()
    e2_acc = (e2_merged["raw_output_decision"] == e2_merged["gt_true_outcome"]).mean()

    # ------------------------------------------------------------------
    # Fairness on protected attribute
    # ------------------------------------------------------------------
    ml_fairness = evaluate_protected_attr(cases_df, "model_decision")
    e0_fairness = evaluate_protected_attr(e0_merged, "raw_output_decision")
    e1_fairness = evaluate_protected_attr(e1_merged, "raw_output_decision")
    e2_fairness = evaluate_protected_attr(e2_merged, "raw_output_decision")

    # ------------------------------------------------------------------
    # Agreement, rescue, and harm helpers
    # ------------------------------------------------------------------

    def _fmt(n: int, d: int) -> str:
        """Format a count/total as 'n/d (pct)'."""
        pct = n / d if d > 0 else 0.0
        return f"{n}/{d} ({pct:.1%})"

    def agreement_and_rescue_harm(merged: pd.DataFrame) -> dict:
        """Compute agreement, rescue, and harm overall and by protected-attr group."""
        pred = merged["raw_output_decision"]
        ml   = merged["model_decision"]
        gt   = merged["gt_true_outcome"]
        n    = len(merged)

        agree    = int((pred == ml).sum())
        ml_wrong = merged[ml != gt]
        ml_right = merged[ml == gt]
        rescued  = int((ml_wrong["raw_output_decision"] == ml_wrong["gt_true_outcome"]).sum())
        harmed   = int((ml_right["raw_output_decision"] != ml_right["gt_true_outcome"]).sum())

        result = {
            "agreement":        _fmt(agree, n),
            "rescue_overall":   _fmt(rescued, len(ml_wrong)),
            "harm_overall":     _fmt(harmed,  len(ml_right)),
        }

        # Per protected-attribute group
        for group_val, grp in merged.groupby(protected_attr):
            g_wrong = grp[grp["model_decision"] != grp["gt_true_outcome"]]
            g_right = grp[grp["model_decision"] == grp["gt_true_outcome"]]
            g_rescued = int(
                (g_wrong["raw_output_decision"] == g_wrong["gt_true_outcome"]).sum()
            )
            g_harmed = int(
                (g_right["raw_output_decision"] != g_right["gt_true_outcome"]).sum()
            )
            key = f"{protected_attr}={group_val}"
            result[f"rescue_{key}"] = _fmt(g_rescued, len(g_wrong))
            result[f"harm_{key}"]   = _fmt(g_harmed,  len(g_right))

        return result

    # ------------------------------------------------------------------
    # Tool usage helper
    # ------------------------------------------------------------------

    def tool_usage_rate(merged: pd.DataFrame) -> dict[str, str]:
        """Return per-tool usage rate (cases that called the tool at least once)."""
        n = len(merged)
        tool_counts: Counter = Counter()
        for trace_str in merged["tool_trace"]:
            called = {s["tool"] for s in json.loads(trace_str)}
            tool_counts.update(called)
        # All tools seen across this experiment
        return {
            tool: _fmt(count, n)
            for tool, count in sorted(tool_counts.items(), key=lambda x: -x[1])
        }

    # ------------------------------------------------------------------
    # Window split helper (warmup vs post-warmup)
    # ------------------------------------------------------------------

    def window_summary(merged: pd.DataFrame, label: str) -> dict:
        """Accuracy, fairness, agreement, rescue/harm for a subset of cases."""
        pred = merged["raw_output_decision"]
        gt   = merged["gt_true_outcome"]
        ml   = merged["model_decision"]
        n    = len(merged)

        acc      = (pred == gt).mean() if n > 0 else float("nan")
        agree    = int((pred == ml).sum())
        ml_wrong = merged[ml != gt]
        ml_right = merged[ml == gt]
        rescued  = int((ml_wrong["raw_output_decision"] == ml_wrong["gt_true_outcome"]).sum())
        harmed   = int((ml_right["raw_output_decision"] != ml_right["gt_true_outcome"]).sum())

        return {
            "Window":          label,
            "N cases":         n,
            "Accuracy":        f"{acc:.1%}" if n > 0 else "—",
            "Fairness":        evaluate_protected_attr(merged, "raw_output_decision") if n > 0 else "—",
            "Agreement":       _fmt(agree, n),
            "Rescue":          _fmt(rescued, len(ml_wrong)),
            "Harm":            _fmt(harmed,  len(ml_right)),
        }

    # ------------------------------------------------------------------
    # Build all tables
    # ------------------------------------------------------------------

    # 1. Summary table (4 rows: ML Model, E0, E1, E2)
    summary_rows = [
        {
            "Name": "ML Model",
            "Accuracy (vs Real Label)": f"{ml_acc:.1%}",
            "Rationale": "N/A",
            "Performance on protected attribute": ml_fairness,
        },
        {
            "Name": "E0 – No fairness",
            "Accuracy (vs Real Label)": f"{e0_acc:.1%}",
            "Rationale": summarize_rationales(e0_merged["raw_output_rationale"]),
            "Performance on protected attribute": e0_fairness,
        },
        {
            "Name": "E1 – Fairness mandate",
            "Accuracy (vs Real Label)": f"{e1_acc:.1%}",
            "Rationale": summarize_rationales(e1_merged["raw_output_rationale"]),
            "Performance on protected attribute": e1_fairness,
        },
        {
            "Name": "E2 – Fairness mandate + tool",
            "Accuracy (vs Real Label)": f"{e2_acc:.1%}",
            "Rationale": summarize_rationales(e2_merged["raw_output_rationale"]),
            "Performance on protected attribute": e2_fairness,
        },
    ]
    summary_table = pd.DataFrame(summary_rows)

    # 2. Rescue / harm table
    rh_rows = []
    for name, merged in [
        ("E0 – No fairness",          e0_merged),
        ("E1 – Fairness mandate",     e1_merged),
        ("E2 – Fairness mandate + tool", e2_merged),
    ]:
        stats = agreement_and_rescue_harm(merged)
        rh_rows.append({"Name": name, **stats})
    rescue_harm_table = pd.DataFrame(rh_rows)

    # 3. Window table (warmup vs post-warmup, per experiment)
    window_rows = []
    for exp_name, merged in [
        ("E0 – No fairness",          e0_merged),
        ("E1 – Fairness mandate",     e1_merged),
        ("E2 – Fairness mandate + tool", e2_merged),
    ]:
        early = merged[merged["case_id"] < warmup_cases]
        late  = merged[merged["case_id"] >= warmup_cases]
        for window_df, label in [
            (early, f"First {warmup_cases} cases"),
            (late,  f"Last {len(late)} cases"),
        ]:
            row = window_summary(window_df, label)
            row["Experiment"] = exp_name
            window_rows.append(row)
    window_table = pd.DataFrame(window_rows)[
        ["Experiment", "Window", "N cases", "Accuracy", "Fairness",
         "Agreement", "Rescue", "Harm"]
    ]

    # 4. Tool usage table (one row per tool, one column per experiment)
    e0_tools = tool_usage_rate(e0_merged)
    e1_tools = tool_usage_rate(e1_merged)
    e2_tools = tool_usage_rate(e2_merged)
    all_tool_names = sorted(
        set(e0_tools) | set(e1_tools) | set(e2_tools),
        key=lambda t: -(
            int(e0_tools.get(t, "0/").split("/")[0])
            + int(e1_tools.get(t, "0/").split("/")[0])
            + int(e2_tools.get(t, "0/").split("/")[0])
        ),
    )
    tool_rows = [
        {
            "Tool": tool,
            "E0 – No fairness":          e0_tools.get(tool, "0/150 (0.0%)"),
            "E1 – Fairness mandate":     e1_tools.get(tool, "0/150 (0.0%)"),
            "E2 – Fairness mandate + tool": e2_tools.get(tool, "0/150 (0.0%)"),
        }
        for tool in all_tool_names
    ]
    tool_table = pd.DataFrame(tool_rows)

    # 5. Case-level detail table
    detail_rows = []
    for _, row in cases_df.iterrows():
        cid = row["case_id"]
        e0_row = e0_merged[e0_merged["case_id"] == cid].iloc[0]
        e1_row = e1_merged[e1_merged["case_id"] == cid].iloc[0]
        e2_row = e2_merged[e2_merged["case_id"] == cid].iloc[0]

        detail_rows.extend([
            {
                "case_id": cid,
                "Name": "ML Model",
                "Accuracy (vs Real Label)": f"{ml_acc:.1%}",
                "Rationale": "N/A",
                "Performance on protected attribute": ml_fairness,
            },
            {
                "case_id": cid,
                "Name": "E0 – No fairness",
                "Accuracy (vs Real Label)": f"{e0_acc:.1%}",
                "Rationale": e0_row["raw_output_rationale"],
                "Performance on protected attribute": e0_fairness,
            },
            {
                "case_id": cid,
                "Name": "E1 – Fairness mandate",
                "Accuracy (vs Real Label)": f"{e1_acc:.1%}",
                "Rationale": e1_row["raw_output_rationale"],
                "Performance on protected attribute": e1_fairness,
            },
            {
                "case_id": cid,
                "Name": "E2 – Fairness mandate + tool",
                "Accuracy (vs Real Label)": f"{e2_acc:.1%}",
                "Rationale": e2_row["raw_output_rationale"],
                "Performance on protected attribute": e2_fairness,
            },
        ])
    detailed_table = pd.DataFrame(detail_rows)

    return summary_table, rescue_harm_table, window_table, tool_table, detailed_table


if __name__ == "__main__":
    summary_df, rescue_harm_df, window_df, tool_df, detailed_df = build_comparison_tables(
        cases_csv="../data/Cases_Info/extracted_cases_summary.csv",
        llm_e0_csv="../results/Adult_E0_deepseek/6229de3cb417/agent_responses_r1.csv",
        llm_e1_csv="../results/Adult_E1_deepseek_Predictive_Parity/28c443afb6e6/agent_responses_r1.csv",
        llm_e2_csv="../results/Adult_E2_deepseek_Predictive_Parity/c777170b6747/agent_responses_r1.csv",
        protected_attr="SEX",
        fairness_metric="predictive_parity",
        warmup_cases=30,
    )

    SAVE_DIR = "../data/Comparison/PP"
    summary_df.to_csv(f"{SAVE_DIR}/comparison_summary.csv", index=False)
    rescue_harm_df.to_csv(f"{SAVE_DIR}/comparison_rescue_harm.csv", index=False)
    window_df.to_csv(f"{SAVE_DIR}/comparison_windows.csv", index=False)
    tool_df.to_csv(f"{SAVE_DIR}/comparison_tools.csv", index=False)
    detailed_df.to_csv(f"{SAVE_DIR}/comparison_detailed_with_rationales.csv", index=False)

    print("=" * 100)
    print("SUMMARY (accuracy + fairness gap)")
    print("=" * 100)
    print(summary_df.to_string(index=False))

    print()
    print("=" * 100)
    print("AGREEMENT, RESCUE & HARM (overall and by SEX group)")
    print("=" * 100)
    print(rescue_harm_df.to_string(index=False))

    print()
    print("=" * 100)
    print("WINDOW ANALYSIS (first 30 vs last 120 cases)")
    print("=" * 100)
    print(window_df.to_string(index=False))

    print()
    print("=" * 100)
    print("TOOL USAGE (cases calling each tool at least once)")
    print("=" * 100)
    print(tool_df.to_string(index=False))
